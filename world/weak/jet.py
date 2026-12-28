from letters import *
S = Pic('desert-jet_hull_with_wings'); B = big(S.n, .55); L = lambda I: I @ np.array([.299, .587, .114])
S.patch(lambda x, y: (x < 132.2) & (y < 71.6), B, 5)                                                    # end wall inside the hull: the invented words MARINES
S.patch(rect(100.6, 74.4, 119.2, 111), B, 4)                                                            # its small grille, an invented word as well
S.patch(lambda x, y: np.hypot(x - 363.2, y - 401.4) < 14.6, B, 3)                                        # porthole
S.patch(rect(424, 164, 474, 247), B, 5)                                                                  # red wing tip: an invented star
S.patch(lambda x, y: (np.hypot(x - 221.4, y - 197.9) < 24) | ((x > 177.6) & (x < 265.2) & (y > 188.3) & (y < 205.7)), B, 4)      # the two star badges (their red and white bars had become yellow and blue)
S.patch(lambda x, y: (np.hypot((x - 162.2) * 1.08, y - 407.6) < 24) | ((x > 119.5) & (x < 205.8) & (y > 397.9) & (y < 415)), B, 4)
S.patch(lambda x, y: (x > 262) & (x < 426) & (np.abs(y - (172 + (x - 300) * .1)) < 9), B, 5)             # invented letters in the row of rivets
c, s_ = np.cos(np.radians(29)), np.sin(np.radians(29)); S.patch(lambda x, y: (np.abs((x - 300) * c + (y - 402.8) * s_) < 16) & (np.abs(-(x - 300) * s_ + (y - 402.8) * c) < 3.1), big(S.n, 1.), 4, .8)      # word on the yellow arrow: not readable in the original, so it stays the original's
S.text('VMTA-667', fonts('VMTA-667', ['arialbd.ttf']), (60.5, 408, 81, 11.6, 0, 0, 0), (2, 1.5, 3, 1.2, .01, .05, 0), lambda I: L(I) < 95, tol=60, ink=(34, 22, 18), mu=1.5, mv=1.5, grain=6, wear=.12, sig=6)
S.save()
