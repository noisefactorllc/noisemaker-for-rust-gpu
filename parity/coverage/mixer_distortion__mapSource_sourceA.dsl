search mixer, synth

cell()
.write(o0)

noise(ridges: true)
.distortion(displacementTex: read(o0), mapSource: sourceA)
.write(o1)
