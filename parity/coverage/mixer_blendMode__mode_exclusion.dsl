search mixer, synth

noise(ridges: true, colorMode: mono)
.write(o0)

perlin()
.blendMode(blendTex: read(o0), mode: exclusion)
.write(o1)
