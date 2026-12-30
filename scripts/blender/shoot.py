"""Pictures of a file from given places: blender -b FILE --python shoot.py -- FOLDER LIST.json WIDTH HEIGHT. The file itself stays as it is."""
import json
import math
import sys

import bpy
from mathutils import Vector

folder, rows, wide, high = sys.argv[sys.argv.index("--") + 1 :]
scene = bpy.context.scene
scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = int(wide), int(high), 100
scene.eevee.taa_render_samples = 16
scene.render.image_settings.file_format, scene.render.image_settings.quality = "JPEG", 92
eye = bpy.data.objects.new("Shoot", bpy.data.cameras.new("Shoot"))
eye.data.sensor_fit, eye.data.clip_start, eye.data.clip_end = "HORIZONTAL", 0.2, 20000
scene.collection.objects.link(eye)
scene.camera = eye
for q in json.load(open(rows)):
    eye.data.angle_x, eye.location = math.radians(q["wide"]), q["eye"]
    eye.rotation_euler = (Vector(q["aim"]) - Vector(q["eye"])).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = f"{folder}/{q['name']}.jpg"
    bpy.ops.render.render(write_still=True)
