from letters import *
S = Pic('racing-rac_fire_truck'); CAP = ['timesbd.ttf', 'georgiab.ttf', 'cambriab.ttf']; SAN = ['arialbd.ttf', 'framd.ttf']; q = np.pi / 4 * .985; WHITE = (252, 250, 246); RED = (196, 18, 4)
red = lambda I: (I[..., 1] < 215) | (I[..., 2] < 205); green = lambda I: I[..., 0] < 168; pale = lambda I: I[..., 1] > 40
fr = (2.5, 1.2, 3, .7, .06, .2, 0)
for nm, cx, cy, a, sm in (('left', 64.6, 86.6, -q, (64.2, 65.1)), ('right', 485.6, 86.2, q, (485.6, 486.7))):
    S.text('First In Service, ' + nm, fonts('First In Service', ['timesbi.ttf', 'georgiaz.ttf', 'palabi.ttf']), (cx, cy, 37.5, 4.2, a, 0, 0), fr, red, bg=WHITE, tol=26, ink=(192, 26, 18), mu=1.2, mv=.6, wipe_mu=1.5, wipe_mv=.75, keep=lambda x, y: (x > sm[0]) & (x < sm[1]))
for nm, cx, lo, hi in (('left', 178, 176.35, 179.5), ('right', 357, 355.6, 358.5)): S.text('DIAL, ' + nm, fonts('DIAL', SAN, (0, .1), True), (cx, 70.7, 2.3, 11.4, 0, 0, 0), (.5, .7, .5, .7, .02, .04, 0), pale, bg=RED, tol=36, ink=(252, 248, 244), mu=.3, mv=.8, wipe_mu=1.1, wipe_mv=2.2, sig=3, keep=lambda x, y: (x < lo) | (x > hi))
S.text('KEEP BACK', fonts('KEEP BACK', ['tahomabd.ttf', 'arialbd.ttf', 'framd.ttf']), (271.6, 107.9, 24.6, 3.2, 0, 0, 0), (1, .7, 1, .4, .02, .1, 0), lambda I: (I[..., 0] - I[..., 1] > 18) | (I[..., 1] < 178), tol=22, ink=(196, 24, 28), mv=1., wipe_mv=1.4)
for nm, cx in (('left', 42.4), ('right', 472.1)): S.text('ENGINE, ' + nm, fonts('ENGINE', CAP, (.08, .16)), (cx, 463.8, 20.5, 2.9, 0, 0, 0), (1, .7, 1, .4, .02, .08, 0), lambda I: I[..., 1] > 42, bg=RED, tol=36, ink=(196, 214, 98), wipe_mu=2)
G = (100, 132, 52)
for nm, cx, lo, hi in (('left', 121.4, 0, 136.3), ('right', 391.8, 377.3, 512)):
    S.text('MYRTLE BEACH, ' + nm, fonts('MYRTLE BEACH', CAP, (.08,)), (cx, 464.1, 30.2, 2.8, 0, 0, 18.3), (.8, .6, 1.2, .3, .04, .04, 1.5), green, bg=RED, tol=36, ink=G, mv=1., mu=1.2, wipe_mu=1., wipe_mv=.75, keep=lambda x, y: (x < lo) | (x > hi))
    S.text('FIRE DEPT, ' + nm, fonts('FIRE DEPT', CAP, (0, .08)), (cx + .2, 483.3, 22.4, 2.7, 0, 0, -20.4), (.8, .6, 1.2, .3, .04, .04, 1.5), green, bg=RED, tol=36, ink=G, mv=.8, mu=1.2, wipe_mu=1.4, wipe_mv=1.1)
for nm, cx in (('left', 123.6), ('right', 390.)): S.text('ISO CLASS 1, ' + nm, fonts('ISO CLASS 1', ['arialbd.ttf'], (0, .06)), (cx, 491.1, 19.5, 2.85, 0, 0, 0), (.8, .6, .8, .3, .02, .06, 0), lambda I: I.min(-1) < 215, bg=WHITE, tol=26, ink=(58, 34, 28), mv=.7, wipe_mu=1.6, wipe_mv=.8)
o = Image.open('png/racing-rac_fire_truck-orig.png').convert('RGB'); L = np.asarray(o.resize((2048, 2048), Image.BICUBIC), float)
S.patch(rect(149.4, 489.1, 156.6, 493.4), L, 0, .5); S.patch(rect(356.4, 489.1, 364.6, 493.4), L, 0, .5)      # tiny red word beside the lamp: not readable in the original either, so it stays as soft as there
S.save()
