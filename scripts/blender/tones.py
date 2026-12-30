"""What a photo from a plane says of the colours one sees from the road. For the live file's materials (looks.py) and for whoever takes the land out of it.

A photo from a plane is bluish by the haze below it, and it is lit until its dark meadows can be read. Measured against photographs from the road, with the asphalt in both as the measure: a plant's red against its green is nearly right as
it is, its blue is all haze; and what is bright from above is less so from the side."""

PLANTS = (0.38, 0.45, 0.03, 0.22)  # green = first * green ^ second, red as the photo has it, blue = third + fourth * red against the green
SHADE = 0.9  # the most blue against green that ground has: what is bluer lay in the shade, where a photo from a plane shows the light of the sky
SOILS = (0.16, -0.6, (1.08, 0.97, 0.95))  # light = first * brightness ^ second, times a tint; a field in spring is damp under its crust, and one sees the sides of its clods
GROWS = (1.04, 1.35)  # green against red: up to the first it is bare soil, from the second on something grows
