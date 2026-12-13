search synth, mixer
seed 5
let n = noise()
noise(_id: "hero").blendMode(_seed: 9, blendTex: noise()).write(o0)
noise().blendMode(blendTex: n).write(o1)
render(o0)
