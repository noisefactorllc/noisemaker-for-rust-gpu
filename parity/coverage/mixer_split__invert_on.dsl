search mixer, synth

noise(ridges: true, colorMode: mono)
.write(o0)

noise(seed: 2, ridges: true)
.split(blendTex: read(o0), softness: 1, invert: on)
.write(o1)
