search mixer, synth

noise(ridges: true, colorMode: mono)
.write(o0)

noise(ridges: true)
.centerMask(blendTex: read(o0), mix: -75, blendMode: hardLight)
.write(o1)
