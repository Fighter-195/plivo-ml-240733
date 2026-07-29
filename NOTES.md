# NOTES

1. Our model relies heavily on psycholinguistic "pre-pausal lengthening" signals found strictly in the final 300ms before speech stops.
2. The dominant acoustic features are Spectral Tilt (capturing vocal effort relaxation) and H1-H2 difference (capturing vocal fry/creak).
3. We avoid deep neural networks because 496 samples inherently starve deep learning architectures, leading to severe overfitting.
4. Instead, we project 46 physics-informed DSP features into a sparse Support Vector Machine (RBF kernel) to carve out the widest, most robust margin.
5. The model still occasionally fails on highly enthusiastic, trailing "hold" words where pitch naturally drops (mimicking an EOT).
6. It can also falsely flag loud, sudden hesitations (like sharp inhalations) that disrupt the spectral tilt calculation.
7. Furthermore, we discovered that raw AUC is highly deceptive for this problem's official metric; absolute calibration is king.
8. We utilized Platt Scaling (Sigmoid Calibration) to perfectly map the SVM's probabilities into an S-curve, satisfying the rigid <= 5% false-cutoff rule while crushing the delay latency.
9. With one more day, I would integrate a precise formant-tracking algorithm (LPC root stabilization) specifically tuned for telephone-band 16kHz audio to decouple semantic resonance from pure vocal fold tension.
10. I would also experiment with explicit sequence alignment models (like constrained DTW) on the F0 contour to better template-match trailing intonations across regional dialects.
