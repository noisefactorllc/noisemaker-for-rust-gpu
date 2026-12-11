search mixer, synth

pattern()
.write(o0)

noise(ridges: true)
.uvRemap(uvTex: read(o0), scale: 25, channel: greenBlue)
.write(o1)
