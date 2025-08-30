# Notes

1. Check that eqn (1) works as expected from the 1 col paper.
2. Then check that eqns (1.9) work as expected ignoring G. The aim of that is to make sure that decoherence does not affect the system (i.e., we work in a smaller time scale).
3. Remember that Delta(t) is equal to delta+\dot{\phi(t)} from eqns (1.9).
4. Beware of units! In some cases things are normalised, so you should take care of that.
5. In the first phase, keep Omega just without the parenthesis term in 1.4 that makes it complex.
6. When you repeat the computations using complex Omega, there will be an additional phase in the modified RC protocol, so take care to keep that phase there.
7. |Omega| is what matters in inversion, the phase is most probably useless.
8. Then play around with G==0 (particles far away) and then change R below 20nm, where interference occurs.
9. What changes in our cases is the delta parameter, not Omega (which is typically constant).
10. Try Omega at 1ps^{-1} up to 10ps^{-1} or maybe in the realm of >0.2ps^{-1}.
11. Most probably, also try 5ps^{-1} which seems to work nicely.

## About the thesis

1. Use some PhD thesis that will be shared regarding plasmonic stuff.
2. Mention a few things about quantum computers and basics about qubit control.
3. Be verbose in terms of how results are derived.
4. Add comments regarding everything!

## TODO

### Chapter 4

- [ ] You start by presenting diagrams for k=1...5 and various phases, to demonstrate how phase is insignificant in optimal timings computation.
- [x] You present things without decays and G to show we are in the correct time scale.
- [x] Then, introduce decays, one by one, to show that things actually are not essentially affected by decays.
- [ ] Then, play around with G by modifying R to show any interference occuring.
- [ ] Also, when presenting things, repeat for various combinations of k and v (the ones hardcoded, to begin with), to explore any differences among the various optimal pulses.
- [x] Also, for G try different distances and different time durations.
- [ ] At some point, introduce a linear chirp (maybe?) or at least try it off the record?
- [ ] NOTE: Maybe create a heatmap with the final excitonic population as a function of both v and detuning (which you should find where to vary?)  
