from letters import *
S = Pic('stunt-football_offensive'); L = lambda I: I @ np.array([.299, .587, .114])
S.text('SCHUTT', fonts('SCHUTT', ['arialbi.ttf', 'framdit.ttf', 'verdanaz.ttf'], (0, .04)), (450, 110, 17.6, 4.4, np.pi / 2, 0, 0), (1, 1, 1.5, .7, .03, .25, 0), lambda I: L(I) < 222, tol=30, ink=(34, 32, 36), mu=.8, mv=.4, wipe_mu=4.2, wipe_mv=1.2, sig=3, keep=lambda x, y: (y < 98.4) | (y > 122.3))
S.save()
