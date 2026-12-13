"""Exercise the runtime HLSL on a Vulkan adapter. Requires DXC, wgpu 0.33 and numpy.

Run with python scripts/tests/sharpen.py. Set DXC to the compiler executable.
SwiftShader works for the pixel tests. This does not exercise the FSR runtime.
"""

import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import wgpu

SOURCE = Path(__file__).resolve().parents[2] / "crates/larp-gpu/src/sharpen.hlsl"


def compile_filter(folder, hdr, cas):
    cmd = [
        os.environ.get("DXC", "dxc"), "-T", "cs_6_0", "-E", "main", "-O3",
        f"-DSHARPEN_HDR={hdr}", f"-DSHARPEN_CAS={cas}", str(SOURCE),
    ]
    subprocess.run(cmd + ["-Fo", str(folder / "filter.dxil")], check=True)
    # Vulkan uses a shared binding namespace for b0, t0 and u0.
    spv = folder / "filter.spv"
    subprocess.run(cmd + [
        "-spirv", "-fvk-t-shift", "1", "0", "-fvk-u-shift", "2", "0",
        "-Fo", str(spv),
    ], check=True)
    return spv.read_bytes()


def dispatch(device, code, data, strength, split=False):
    height, width, _ = data.shape
    size = (width, height, 1)
    shader = device.create_shader_module(code=code)
    params = device.create_buffer_with_data(
        data=struct.pack("IIfI", width, height, strength, int(split)), usage=wgpu.BufferUsage.UNIFORM
    )
    usage = wgpu.TextureUsage
    src = device.create_texture(
        size=size, format="rgba32float", usage=usage.TEXTURE_BINDING | usage.COPY_DST
    )
    dst = device.create_texture(
        size=size, format="rgba32float", usage=usage.STORAGE_BINDING | usage.COPY_SRC
    )
    layout = {"bytes_per_row": width * 16, "rows_per_image": height}
    device.queue.write_texture({"texture": src}, data, layout, size)
    pipe = device.create_compute_pipeline(
        layout="auto", compute={"module": shader, "entry_point": "main"}
    )
    group = device.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
        {"binding": 0, "resource": {"buffer": params, "offset": 0, "size": 16}},
        {"binding": 1, "resource": src.create_view()},
        {"binding": 2, "resource": dst.create_view()},
    ])
    encoder = device.create_command_encoder()
    compute = encoder.begin_compute_pass()
    compute.set_pipeline(pipe)
    compute.set_bind_group(0, group)
    compute.dispatch_workgroups((width + 7) // 8, (height + 7) // 8)
    compute.end()
    device.queue.submit([encoder.finish()])
    result = device.queue.read_texture({"texture": dst}, layout, size)
    return np.frombuffer(result, np.float32).reshape(data.shape)


def check_subpixel_pan(device, code):
    """Reject extra shimmer on alternating texels while sharpening coherent edges."""
    # Pack eight subpixel phases into one dispatch. Omit borders from the
    # measurements so no 3x3 footprint crosses between phases or patterns.
    phase = np.arange(8)[:, None, None] / 8
    y, x = np.mgrid[:64, :128]
    moving_x = x - phase
    pattern = np.cos(.95 * np.pi * moving_x) * np.cos(.91 * np.pi * y)
    edge = .15 + .6 / (1 + np.exp(-(moving_x - 55) * 1.7))
    samples = np.where(y < 32, .35 + .0015 * x + .035 * pattern, edge)
    frames = np.ones((*samples.shape, 4), np.float32)
    frames[..., :3] = samples[..., None]
    packed = frames.reshape(-1, 128, 4)
    filtered = dispatch(device, code, packed, .5).reshape(frames.shape)

    def variation(frame):
        return np.abs(np.diff(frame[:, 2:30, 3:-3, 0], axis=0)).mean()

    def edge_contrast(frame):
        return np.diff(frame[:, 36:60, :, 0], axis=2).max(axis=2).mean()

    baseline, result = variation(frames), variation(filtered)
    assert result <= baseline * 1.01, (baseline, result)
    assert edge_contrast(filtered) > edge_contrast(frames)
    # The shader must treat horizontal and vertical detail symmetrically.
    rotated = dispatch(device, code, packed.transpose(1, 0, 2).copy(), .5)
    np.testing.assert_allclose(rotated.transpose(1, 0, 2).reshape(frames.shape),
                               filtered, atol=1e-5)
    print(f"Pan variation {baseline:.6f} -> {result:.6f}, "
          f"edge contrast {edge_contrast(frames):.6f} -> {edge_contrast(filtered):.6f}")


def check(device, folder, hdr, cas):
    # Non-multiple of 8 to exercise boundary threads. Hard step at the top,
    # soft transitions in the middle, a single bright sample at the bottom.
    data = np.ones((17, 31, 4), np.float32)
    data[:, :, :3] = [.8, .6, .4]
    data[:, :15, :3] *= .25
    data[6:9, 11:19, :3] *= np.array([.4, .43, .45, .55, .62, .68, .8, .85])[None, :, None]
    data[:, :, 3] = .63
    if hdr:
        data[12, 4, :3] = [12000, 6000, 3000]
    code = compile_filter(folder, hdr, cas)
    out = dispatch(device, code, data, .5)
    assert np.isfinite(out).all()
    np.testing.assert_array_equal(data[..., 3], out[..., 3])
    if cas:
        check_subpixel_pan(device, code)
        split = dispatch(device, code, data, .5, split=True)
        seam = data.shape[1] // 2
        np.testing.assert_array_equal(split[:, :seam], data[:, :seam])
        np.testing.assert_array_equal(split[:, seam:], out[:, seam:])
        np.testing.assert_allclose(out[:3], data[:3], atol=1e-5)
        np.testing.assert_allclose(out[12, 4], data[12, 4], atol=1e-5)
        np.testing.assert_allclose(out[7, :, 0] / out[7, :, 1], 4 / 3, atol=1e-5)
        before, after = [row[7, 15, 0] - row[7, 14, 0] for row in (data, out)]
        assert after > before, (before, after)
    print(f"Passed HDR={hdr}, CAS={cas}")


if __name__ == "__main__":
    adapter = wgpu.gpu.request_adapter_sync()
    print(adapter.info["device"])
    device = adapter.request_device_sync(required_features=[
        "texture-adapter-specific-format-features", "float32-filterable",
    ])
    with TemporaryDirectory() as tmp:
        for hdr in (0, 1):
            for cas in (0, 1):
                check(device, Path(tmp), hdr, cas)
