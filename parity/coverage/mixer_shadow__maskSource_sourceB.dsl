search mixer, synth

noise(scaleX: 100, scaleY: 100)
.write(o0)

noise(ridges: true, colorMode: mono)
.shadow(blendTex: read(o0), maskSource: sourceB)
.write(o1)
