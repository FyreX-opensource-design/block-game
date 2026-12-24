-- UV faces pack onto a 256x256 sheet. The spinneret is an olive silk gland,
-- not a magenta cube; silk color lives on the held cocoon instead.
local TEX = 256
local pack_u, pack_v, row_h = 0, 0, 0

local function pack(w, h)
  w = math.max(1, math.floor(w + 0.5))
  h = math.max(1, math.floor(h + 0.5))
  if pack_u + w > TEX then
    pack_u = 0
    pack_v = pack_v + row_h
    row_h = 0
  end
  local rect = { pack_u, pack_v, pack_u + w, pack_v + h }
  pack_u = pack_u + w
  if h > row_h then
    row_h = h
  end
  return rect
end

local function uv_for(box)
  local w = math.abs(box[4] - box[1])
  local h = math.abs(box[5] - box[2])
  local d = math.abs(box[6] - box[3])
  return {
    north = pack(w, h),
    south = pack(w, h),
    east = pack(d, h),
    west = pack(d, h),
    up = pack(w, d),
    down = pack(w, d),
  }
end

local function part(name, pivot, box, pose, sheet, extra)
  local rec = { name = name, pivot = pivot, box = box, pose = pose, uv = sheet or uv_for(box) }
  if extra then
    for key, value in pairs(extra) do
      rec[key] = value
    end
  end
  return rec
end

local base = { -12, 0, 4, 12, 20, 40 }
local hind = { -8, 1, 36, 8, 16, 50 }
local tail1 = { -6, 2, 48, 6, 13, 64 }
local tail2 = { -5, 2, 62, 5, 12, 80 }
local tail3 = { -4, 2, 78, 4, 11, 98 }
local tail4 = { -3, 2, 96, 3, 10, 116 }
local tail5 = { -2, 3, 114, 2, 9, 132 }
local spinneret = { -2, 4, 130, 2, 8, 138 }
local rise = { -7, 8, -2, 7, 24, 10 }
local thorax = { -8, 22, -8, 8, 42, 6 }
local head = { -7, 38, -22, 7, 52, -6 }
local snout = { -3, 40, -32, 3, 47, -22 }
local eyes_r = { -8, 43, -21, -6, 51, -11 }
local eyes_l = { 6, 43, -21, 8, 51, -11 }
-- Long enough for a lying biped (player is 1.8 x 0.6). UV uses the
-- original pack size so the sheet layout stays put.
local cocoon = { -7, 12, -26, 7, 32, 4 }

return {
  id = "silkin",
  name = "Silkin",
  health = 28,
  radius = 1.2,
  height = 3.35,
  eye = 2.9,
  walk_speed = 1.6,
  run_speed = 3.4,
  loot = "entities/silkin",
  model = {
    type = "lua",
    texture = "entity/silkin.png",
    texture_size = { 256, 256 },
    parts = (function()
      local femur = uv_for({ -22, 36, -5, -8, 39, -3 })
      local tip = uv_for({ -25, 26, -5, -20, 38, -3 })
      return {
        part("base", { 0, 10, 22 }, base, "still"),
        -- Naga-style links: box runs +Z from the pivot, UV kept from the old pack.
        part("hind", { 0, 0, 0 }, { -8, 0, -1, 8, 15, 13 }, "wave", uv_for(hind), { phase = 0.2, amp = 0.08 }),
        part("tail1", { 0, 0, 0 }, { -6, 0, -1, 6, 11, 15 }, "wave", uv_for(tail1), { phase = 0.6, amp = 0.14 }),
        part("tail2", { 0, 0, 0 }, { -5, 0, -1, 5, 10, 17 }, "wave", uv_for(tail2), { phase = 1.2, amp = 0.22 }),
        part("tail3", { 0, 0, 0 }, { -4, 0, -1, 4, 9, 19 }, "wave", uv_for(tail3), { phase = 1.8, amp = 0.30 }),
        part("tail4", { 0, 0, 0 }, { -3, 0, -1, 3, 8, 19 }, "wave", uv_for(tail4), { phase = 2.4, amp = 0.38 }),
        part("tail5", { 0, 0, 0 }, { -2, 0, -1, 2, 6, 17 }, "wave", uv_for(tail5), { phase = 3.0, amp = 0.46 }),
        part("spinneret", { 0, 0, 0 }, { -2, 0, -1, 2, 4, 7 }, "wave", uv_for(spinneret), { phase = 3.4, amp = 0.50 }),
        part("rise", { 0, 16, 4 }, rise, "still"),
        part("thorax", { 0, 32, -1 }, thorax, "still"),
        part("cocoon", { 0, 22, -10 }, cocoon, "cocoon", uv_for({ -5, 16, -14, 5, 30, -2 })),
        part("head", { 0, 45, -14 }, head, "look"),
        part("snout", { 0, 43, -22 }, snout, "look"),
        part("eyes_r", { -7, 47, -16 }, eyes_r, "look"),
        part("eyes_l", { 7, 47, -16 }, eyes_l, "look"),
        part("arm_r1", { -8, 38, -4 }, { -22, 36, -5, -7, 39, -3 }, "hold", femur, { phase = 0.0 }),
        part("arm_r1_tip", { -22, 38, -4 }, { -25, 26, -5, -20, 38, -3 }, "hold", tip, { phase = 0.0, parent = "arm_r1" }),
        part("arm_l1", { 8, 38, -4 }, { 7, 36, -5, 22, 39, -3 }, "hold", femur, { phase = 3.1416 }),
        part("arm_l1_tip", { 22, 38, -4 }, { 20, 26, -5, 25, 38, -3 }, "hold", tip, { phase = 3.1416, parent = "arm_l1" }),
        part("arm_r2", { -8, 34, -1 }, { -22, 32, -2, -7, 35, 0 }, "hold", femur, { phase = 3.1416 }),
        part("arm_r2_tip", { -22, 34, -1 }, { -25, 22, -2, -20, 34, 0 }, "hold", tip, { phase = 3.1416, parent = "arm_r2" }),
        part("arm_l2", { 8, 34, -1 }, { 7, 32, -2, 22, 35, 0 }, "hold", femur, { phase = 0.0 }),
        part("arm_l2_tip", { 22, 34, -1 }, { 20, 22, -2, 25, 34, 0 }, "hold", tip, { phase = 0.0, parent = "arm_l2" }),
        part("arm_r3", { -8, 30, 1 }, { -20, 28, 0, -7, 31, 2 }, "hold", femur, { phase = 0.0 }),
        part("arm_r3_tip", { -20, 30, 1 }, { -23, 17, 0, -18, 30, 2 }, "hold", tip, { phase = 0.0, parent = "arm_r3" }),
        part("arm_l3", { 8, 30, 1 }, { 7, 28, 0, 20, 31, 2 }, "hold", femur, { phase = 3.1416 }),
        part("arm_l3_tip", { 20, 30, 1 }, { 18, 17, 0, 23, 30, 2 }, "hold", tip, { phase = 3.1416, parent = "arm_l3" }),
        part("arm_r4", { -8, 26, 3 }, { -18, 24, 2, -7, 27, 4 }, "hold", femur, { phase = 3.1416 }),
        part("arm_r4_tip", { -18, 26, 3 }, { -21, 12, 2, -16, 26, 4 }, "hold", tip, { phase = 3.1416, parent = "arm_r4" }),
        part("arm_l4", { 8, 26, 3 }, { 7, 24, 2, 18, 27, 4 }, "hold", femur, { phase = 0.0 }),
        part("arm_l4_tip", { 18, 26, 3 }, { 16, 12, 2, 21, 26, 4 }, "hold", tip, { phase = 0.0, parent = "arm_l4" }),
      }
    end)(),
  },
  goals = {
    { priority = 1, type = "silkin_crush", damage = 10, reach = 2.6, range = 12 },
    { priority = 2, type = "silkin", damage = 2, reach = 2.4, range = 18 },
    { priority = 2.5, type = "silkin_nest" },
    { priority = 3, type = "wander" },
  },
  spawn = {
    group = "hostile",
    order = 3,
    weight = 0.15,
    max = 1,
    time = "any",
    dimensions = { "overworld" },
    biomes = {
      "forest",
      "birch_forest",
      "birch_forest_hills",
      "pine_forest",
      "spruce_forest",
      "redwood_forest",
      "arctic_forest",
      "jungle",
      "wooded_mountains",
    },
    headroom = 4,
    group_size = { 1, 1 },
  },
}
