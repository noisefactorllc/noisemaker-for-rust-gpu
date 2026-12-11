search synth, synth3d, render

noise(scaleX: 90, scaleY: 90, colorMode: mono, speed: 0).write(o1)
gradient(type: fourCorners, color1: #006e94, color2: #24e4ff, color3: #bcff46, color4: #efffff).write(o2)
heightmap3d(heightTex: read(o1), colorTex: read(o2)).renderLandscape3d(rotation: vec3(44.11775, 324.294112, 330.596648), translation: vec3(0, 0, -1), zoom: 1.12, lightDirection: vec3(-0.4, 0.85, 0.6), panY: -0.31, viewMode: perspective, filtering: isosurface).write(o0)
render(o0)
