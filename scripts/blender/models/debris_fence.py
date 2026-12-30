"""Blocks of concrete, 4 m long and straight in face, with a high net on them that leans over the road at its top: before stands and paths."""
SIZE = (4.0, 0.6, 3.75)
FROM = "blocks of 4 m, 1.05 m high; the net reaches 2.5 m over them, that is 2.4 times the block's height on a photograph taken level with its top"
REPEAT = 4.0


def make(b):
    b.from_kit("wire_mesh")
    b.paint("block", (0.41, 0.385, 0.335), 0.88, wear=1.15, grain=0.6)
    b.paint("fence_post", (0.4, 0.42, 0.43), 0.46, 0.5)
    # Seen from the road: a plain block, with two flat mouths below for the lorry's fork.
    w, low = 1.994, -0.15
    face = [(-w, low), (w, low), (w, 1.05), (-w, 1.05)]
    if b.best:
        face = [(-w, low), (-1.3, low), (-1.26, 0.075), (-0.8, 0.075), (-0.76, low), (0.76, low), (0.8, 0.075), (1.26, 0.075), (1.3, low), (w, low), (w, 1.05), (-w, 1.05)]
    b.profile(face, (-0.2, 0.2), "block", axis="y", soft=0.016)
    # The post: two rolled bars side by side near the joint, their heads bent over the road.
    line = [(-0.1, 1.0), (-0.1, 3.02), (-0.085, 3.12), (-0.04, 3.2), (0.28, 3.54)]
    for x in (-1.945, -1.86) if b.best else (-1.9,):
        b.tube([(x, y, z) for y, z in (line if b.best else [line[0], line[2], line[4]])], "fence_post", 0.032 if b.best else 0.05, 8 if b.best else 4)
    if b.best:
        b.box((-1.98, -1.8), (-0.17, -0.03), (1.045, 1.065), "fence_post")
        for z in (1.6, 2.35, 3.0):
            b.box((-1.93, -1.875), (-0.125, -0.075), (z, z + 0.06), "fence_post")
    net = line if b.best else [line[0], line[2], line[4]]
    out, along, at = 0.045, [0.0], 0.0
    for (y, z), (v, h) in zip(net, net[1:]):
        at += ((v - y) ** 2 + (h - z) ** 2) ** 0.5
        along.append(at)
    b.sheet([[(2.0, y + out, z + 0.06 * (z < 1.1)), (-2.0, y + out, z + 0.06 * (z < 1.1))] for y, z in net], "wire_mesh", uv=[[(x * 1.4, s * 1.4) for x in (0, 4)] for s in along])
    ropes = [(-0.05, 1.11, 0.022), (-0.05, 1.58, 0.009), (-0.05, 2.05, 0.009), (-0.05, 2.52, 0.009), (-0.04, 3.04, 0.02), (0.13, 3.33, 0.009), (0.29, 3.54, 0.022)]
    for y, z, r in ropes if b.best else ropes[::3]:
        b.tube([(2.0, y, z), (-2.0, y, z)], "fence_post", r, 6 if b.best else 3)
