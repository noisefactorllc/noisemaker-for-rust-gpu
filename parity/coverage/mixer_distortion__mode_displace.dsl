search mixer, synth

cell()
.write(o0)

noise(ridges: true)
.distortion(displacementTex: read(o0), mode: displace)
.write(o1)
