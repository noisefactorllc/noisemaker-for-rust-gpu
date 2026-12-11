search synth
noise(seed: 3, scaleX: 30, scaleY: 30).write(o1)
reactionDiffusion(seedTex: read(o1), smoothing: catmullRom4x4).write(o0)
render(o0)
