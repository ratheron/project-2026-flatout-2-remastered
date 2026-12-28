"""Desert Scrap Yard, two more aircraft: the numbers 080 and IO-080, the round seal and one badge had become gauges, smudges or bare paint"""
import sys
from letters import *
L = lambda I: I @ np.array([.299, .587, .114])
S = Pic('desert-junkaircraftsfour'); B = big(S.n, .6)
S.patch(lambda x, y: np.hypot((x - 465.6) / 24.6, (y - 405.6) / 22) < 1, B, 4, .8)                                        # the seal
S.patch(rect(56.5, 399.5, 92.5, 415.5), B, 4, 1)                                                                           # ground under the number, from the original
S.text('080', fonts('080', ['arialbd.ttf', 'verdanab.ttf', 'framd.ttf', 'tahomabd.ttf'], (0, .08, .16)), (74.3, 407.6, 30, 10.6, 0, 0, 0), (1.5, 1, 3, 2, .02, .05, 0), lambda I: np.ones(I.shape[:2], bool) * False, mu=2, mv=1.6, grain=3, wear=.1, ink=(16, 16, 17))
S.save()
S = Pic('desert-junkaircraftsone'); B = big(S.n, .6)
S.patch(lambda x, y: (((x > 203) & (x < 218) & (y > 409.7) & (y < 420)) | ((x > 233) & (x < 248.8) & (y > 411) & (y < 420.8))) & (np.hypot(x - 225.7, y - 415) > 10.8), B, 4, .6)                                                                           # the bars of the badge
S.patch(rect(92, 306, 124, 312.5), B, 4, .8); S.patch(rect(471, 419.3, 497, 423.4), big(S.n, 0.), 6, 1.6)                                  # the line below the number: not readable in the original, it stays the original's
F_ = ['arial.ttf', 'arialbd.ttf', 'framd.ttf', 'bahnschrift.ttf']; pick = lambda I: (L(I) < 135) & (I[..., 0] - I[..., 2] > -4)
S.text('IO-080 fin', fonts('IO-080', F_, (0, .06, .12)), (108.4, 300.5, 28, 7.2, 0, 0, 0), (1, 1, 2, 1, .03, .05, 0), pick, tol=40, mu=2.5, mv=1.2, wipe_mu=3, wipe_mv=1.2, grain=5, wear=.15, ink=(30, 34, 38), sig=4)
S.text('IO-080 nose', fonts('IO-080', F_, (0, .06, .12)), (485.5, 412.7, 27.5, 7.2, 0, 0, 0), (1, 1, 2, 1, .03, .05, 0), lambda I: np.zeros(I.shape[:2], bool), mu=2, mv=1.2, grain=0, wear=.3, ink=(34, 28, 32))
S.save()
