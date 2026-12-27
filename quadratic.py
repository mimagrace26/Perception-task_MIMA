import numpy as np
S = np.load("S.npy"); N = np.load("N.npy"); N = N[N[:,0] >= 175]
for name, P in (("Sasuke", S[S[:,0] >= 175]), ("Naruto", N)):
    for deg in (1, 2):
        c = np.polyfit(P[:,0], P[:,1], deg)
        rms = np.sqrt(np.mean((np.polyval(c, P[:,0]) - P[:,1])**2))
        print(name, "degree", deg, "RMS error", round(rms, 1), "px")
