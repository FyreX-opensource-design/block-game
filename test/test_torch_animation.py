import unittest

import numpy as np

from server.blocks import BLOCKS, face_uses_block_animation, resolve_anim_rects, resolve_render_kind
from server.mesh import build_chunk_mesh
from server.world import World


def _clear_pad(world, y0=8, y1=16):
    world.load_chunk(0, 0, 0)
    for y in range(y0, y1):
        for z in range(0, 8):
            for x in range(0, 8):
                world.set_block(x, y, z, "air")


def _anim_base(block_id="torch"):
    rects = resolve_anim_rects(BLOCKS[block_id])
    return np.asarray(rects[0], dtype=np.float32)


def _uvs_inside(uvs, rect, eps=1e-4):
    arr = np.asarray(uvs, dtype=np.float32).reshape(-1, 2)
    return bool(
        np.all(arr[:, 0] >= rect[0] - eps)
        and np.all(arr[:, 0] <= rect[2] + eps)
        and np.all(arr[:, 1] >= rect[1] - eps)
        and np.all(arr[:, 1] <= rect[3] + eps)
    )


class TorchAnimationTests(unittest.TestCase):
    def test_torch_has_six_animation_frames(self):
        torch = BLOCKS["torch"]
        self.assertEqual(torch.render_kind, 7)
        self.assertEqual(len(torch.anim_rects), 6)
        self.assertAlmostEqual(torch.anim_frame_rate, 0.5)

    def test_wall_and_offset_torches_keep_uv_specs(self):
        for block_id in ("torch_wall_west", "torch_wall_north", "torch_offset"):
            element = BLOCKS[block_id].elements[0]
            self.assertIn("face_uv_specs", element, block_id)
            self.assertIn("texture_rects", element, block_id)
            self.assertEqual(element["face_uv_specs"][0], [7, 7, 9, 16])
            self.assertGreaterEqual(len(BLOCKS[block_id].elements), 3)
            self.assertEqual(resolve_render_kind(BLOCKS[block_id]), 7)
            self.assertEqual(len(resolve_anim_rects(BLOCKS[block_id])), 6)

    def test_standing_torch_mesh_uvs_stay_on_the_torch_tile(self):
        world = World(seed=1, caves=[])
        _clear_pad(world)
        world.set_block(3, 10, 3, "stone")
        world.set_block(3, 11, 3, "torch")
        mesh = build_chunk_mesh(world, 0, 0, 0)
        verts = mesh.cutout[0]
        colors = mesh.cutout_colors
        anim = colors[:, 0] > 1.5
        self.assertGreaterEqual(int(anim.sum()), 20)
        self.assertEqual(int(anim.sum()) % 4, 0)
        rect = _anim_base()
        self.assertTrue(_uvs_inside(verts[anim][:, 6:8], rect))
        self.assertTrue(np.all(colors[anim][:, 1] == 7.0))
        # Top and bottom of the torch use the same flame tile, so they animate too.
        top = np.isclose(verts[:, 4], 1.0)
        self.assertTrue(np.any(anim & top))
        # Flame and rising sparks sit at the top of the block, attached to the stick.
        torch_verts = verts[anim]
        self.assertGreaterEqual(float(torch_verts[:, 1].max()), 11.99)
        self.assertLessEqual(float(torch_verts[:, 1].min()), 11.01)
        # Opposite flame faces must sample the same sprite column at the same position.
        flame = torch_verts[torch_verts[:, 1] > 11.6]
        rect = _anim_base()
        def column_at(mask, axis):
            rows = flame[mask]
            order = np.argsort(rows[:, axis])
            u = (rows[order][:, 6] - rect[0]) / (rect[2] - rect[0]) * 16.0
            return u
        south_u = column_at(np.isclose(flame[:, 5], 1.0), 0)
        north_u = column_at(np.isclose(flame[:, 5], -1.0), 0)
        east_u = column_at(np.isclose(flame[:, 3], 1.0), 2)
        west_u = column_at(np.isclose(flame[:, 3], -1.0), 2)
        np.testing.assert_allclose(south_u, north_u, atol=1e-3)
        np.testing.assert_allclose(east_u, west_u, atol=1e-3)

    def test_wall_torch_mesh_keeps_four_corners_and_tile_uvs(self):
        world = World(seed=1, caves=[])
        _clear_pad(world)
        for y in range(10, 14):
            world.set_block(5, y, 3, "stone")
        world.set_block(4, 11, 3, "torch_wall_west")
        mesh = build_chunk_mesh(world, 0, 0, 0)
        verts = mesh.cutout[0]
        colors = mesh.cutout_colors
        anim = colors[:, 0] > 1.5
        self.assertGreater(int(anim.sum()), 0)
        self.assertEqual(int(anim.sum()) % 4, 0)
        rect = _anim_base()
        uvs = verts[:, 6:8]
        self.assertFalse(np.any(uvs > 1.0))
        self.assertTrue(_uvs_inside(verts[anim][:, 6:8], rect))
        self.assertTrue(np.all(colors[anim][:, 1] == 7.0))

    def test_offset_torch_mesh_uvs_stay_on_the_torch_tile(self):
        world = World(seed=1, caves=[])
        _clear_pad(world)
        world.set_block(3, 10, 3, "stone_slab")
        world.set_block(3, 11, 3, "torch_offset")
        mesh = build_chunk_mesh(world, 0, 0, 0)
        verts = mesh.cutout[0]
        colors = mesh.cutout_colors
        anim = colors[:, 0] > 1.5
        self.assertGreater(int(anim.sum()), 0)
        self.assertEqual(int(anim.sum()) % 4, 0)
        self.assertTrue(_uvs_inside(verts[anim][:, 6:8], _anim_base()))

    def test_golden_oak_animates_bark_faces_after_rotation(self):
        log = BLOCKS["golden_oak_log"]
        log_x = BLOCKS["golden_oak_log_x"]
        self.assertTrue(face_uses_block_animation(log, log.face_uvs[0]))
        self.assertFalse(face_uses_block_animation(log, log.face_uvs[2]))
        self.assertFalse(face_uses_block_animation(log_x, log_x.face_uvs[0]))
        self.assertTrue(face_uses_block_animation(log_x, log_x.face_uvs[2]))

        world = World(seed=1, caves=[])
        _clear_pad(world)
        world.set_block(3, 10, 3, "golden_oak_log_x")
        mesh = build_chunk_mesh(world, 0, 0, 0)
        verts = mesh.vertices
        colors = mesh.colors
        anim = colors[:, 0] > 1.5
        self.assertTrue(np.any(anim))
        # End grain sits on east/west after an X-axis rotation and must stay still.
        east_west = np.abs(verts[:, 3]) > 0.5
        self.assertFalse(np.any(anim & east_west))
        top = np.abs(verts[:, 4]) > 0.5
        self.assertTrue(np.any(anim & top))

    def test_torch_does_not_flash_green_when_animation_wraps(self):
        try:
            import moderngl
            from client.geom import look_at, perspective
            from client.render import Renderer, write_matrix
            from client.texture import build_atlas, build_item_atlas
        except Exception as exc:
            self.skipTest(f"renderer unavailable: {exc}")

        try:
            ctx = moderngl.create_standalone_context()
        except Exception as exc:
            self.skipTest(f"OpenGL context unavailable: {exc}")

        world = World(seed=1, caves=[])
        _clear_pad(world)
        world.set_block(3, 10, 3, "stone")
        world.set_block(3, 11, 3, "torch")
        mesh = build_chunk_mesh(world, 0, 0, 0)
        atlas, size = build_atlas()
        items, item_size = build_item_atlas()
        fbo = ctx.simple_framebuffer((128, 128))
        fbo.use()
        renderer = Renderer(ctx, atlas, size, items, item_size)
        renderer.set_chunk((0, 0, 0), mesh, (0.0, 0.0, 0.0))
        eye = (3.5, 12.2, 6.5)
        vp = perspective(70.0, 1.0, 0.1, 100.0) @ look_at(eye, (3.5, 11.4, 3.5), (0.0, 1.0, 0.0))

        def green_pixels(day_time):
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.disable(moderngl.CULL_FACE)
            write_matrix(renderer.world["vp"], vp)
            renderer.world["camera"].value = eye
            renderer.world["anim_time"].value = float(day_time)
            renderer.world["origin"].value = (0.0, 0.0, 0.0)
            renderer.world["fog_near"].value = 1000.0
            renderer.world["fog_far"].value = 2000.0
            renderer.world["sky_intensity"].value = 1.0
            renderer.world["vision_mode"].value = 0
            renderer.atlas.use(0)
            fbo.clear(0.45, 0.70, 0.95, 1.0, depth=1.0)
            item = renderer.chunks[(0, 0, 0)]
            if item.opaque is not None:
                item.opaque[0].render()
            if item.cutout is not None:
                item.cutout[0].render()
            img = np.frombuffer(fbo.read(components=3), dtype=np.uint8).reshape(128, 128, 3).astype(np.int16)
            green = (img[:, :, 1] > img[:, :, 0] + 25) & (img[:, :, 1] > img[:, :, 2] + 15) & (img[:, :, 1] > 40)
            return int(green.sum())

        self.assertEqual(green_pixels(0.0), 0)
        # Frame 0 returns after 6 frames * 2 ticks. A bad wrap sampled grass at UV 0,0.
        self.assertEqual(green_pixels(12.0), 0)
        self.assertEqual(green_pixels(12.5), 0)
        self.assertEqual(green_pixels(24.0), 0)
