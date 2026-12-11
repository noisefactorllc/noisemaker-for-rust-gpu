search mixer, synth

noise(ridges: true, colorMode: mono)
.write(o0)

noise(ridges: true)
.shapeMask(blendTex: read(o0), invert: sourceB)
.write(o1)
