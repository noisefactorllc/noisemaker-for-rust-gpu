search synth
seed 5
noise(seed: 3, octaves: () => seed % 3 + 1).write(o0)
render(o0)
