from letters import *
S = Pic('racing-rac_ads_small'); B = np.asarray(Image.open('png/racing-rac_ads_large-pub.png').convert('RGB'), float)           # the same signs, twice as large: their lettering is right
def cut(x0, y0, x1, y1, dark):
    I = B[y0 * 4:y1 * 4, x0 * 4:x1 * 4]; A = np.clip((74 - I @ np.array([.299, .587, .114])) / 44, 0, 1) if dark else np.clip((I.min(-1) - 115) / 100, 0, 1); ys, xs = np.nonzero(A > .5); return A[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
fr = (1.2, .9, 1.2, .5, .01, .03, 0)
S.text('energy beverage', {'large sign': cut(384, 85, 480, 100, True)}, (88.2, 177.4, 43, 5.6, 0, 0, 0), fr, lambda I: I[..., 0] > I[..., 2] * .62, bg=(70, 135, 200), tol=70, ink=(108, 30, 36), crisp=.5, wipe_mu=1.5, wipe_mv=1., sig=3)
S.text('Whattahoo corp.', {'large sign': cut(440, 102, 503, 114, False)}, (109.2, 185.2, 25, 3.6, 0, 0, 0), fr, lambda I: I[..., 0] > 70, tol=26, ink=(236, 242, 246), wipe_mu=1.5, wipe_mv=1., sig=3)
S.text('nearing the peak', {'large sign': cut(338, 166, 433, 181, False)}, (193.9, 214, 42, 5.5, 0, 0, 0), fr, lambda I: I[..., 1] > 62, tol=22, ink=(232, 222, 224), wipe_mu=1.5, wipe_mv=.7, sig=3)
S.text('motor oil', {'large sign': cut(360, 205, 409, 217, False)}, (193, 233.6, 20, 4., 0, 0, 0), fr, lambda I: I[..., 1] > 62, tol=22, ink=(232, 222, 224), wipe_mu=1.5, wipe_mv=.9, sig=3)
S.save()
