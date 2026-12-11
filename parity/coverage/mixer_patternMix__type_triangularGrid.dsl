search mixer, synth

noise(ridges: true, colorMode: mono)
.write(o0)

noise(ridges: true)
.patternMix(blendTex: read(o0), type: triangularGrid)
.write(o1)
