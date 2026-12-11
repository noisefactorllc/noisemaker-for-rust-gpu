search mixer, synth

noise(seed: 1, ridges: true)
.write(o0)

perlin()
.applyMode(blendTex: read(o0), mode: saturation)
.write(o1)
