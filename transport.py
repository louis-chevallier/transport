import numpy as np
import matplotlib.pyplot as plt
import time
import sys, os, pickle
import tkinter as tk
import numpy as np
import matplotlib.pylab as pl
import ot
import ot.plot
from ot.datasets import make_1D_gauss as gauss
from utillc import *
import numpy as np
from scipy.optimize import minimize, shgo
from tkinter import *
utillc.print_everything()

root = "."

n = 2001  # nb samples
n3 = n//3
S=4
xt = np.random.uniform(0, S, (n, 2))
def compute(x1=1, y1=2, x2=2, y2=3, x3=3, y3=2, draw=False) :
	#EKON(x1.shape)
	mu_s = np.array([-2, 0])
	cov_s = np.array([[1, 0], [0, 1]])/50/3/4

	mu_t = np.array([4, 4])
	cov_t = np.array([[1, -0.8], [-0.8, 1]])

	l1 = lambda x,y	 : ot.datasets.make_2D_samples_gauss(n//3, (x, y), cov_s)
	l = lambda x,y	: np.asarray([[x]*n3,[y]*n3]).T

	xs = np.vstack((l(x1, y1), l(x2, y2), l(x3, y3)))

	#xt = ot.datasets.make_2D_samples_gauss(n, mu_t, cov_t)

	#EKON(xt.shape)
	#EKON(xs.shape)
	#EKON(xt)
	a, b = np.ones((n,)) / n, np.ones((n,)) / n	 # uniform distribution on samples
	#EKON(a.shape, b.shape)
	# loss matrix
	M = ot.dist(xs, xt)

	if draw :
	  pl.figure(1)
	  pl.plot(xs[:, 0], xs[:, 1], "+b", label="Source samples")
	  pl.plot(xt[:, 0], xt[:, 1], "xr", label="Target samples")
	  pl.legend(loc=0)
	  pl.title("Source and target distributions")

	if False :
	  pl.figure(2)
	  pl.imshow(M, interpolation="nearest")
	  pl.title("Cost matrix M")

	#G0 = ot.emd(a, b, M)

	dd = ot.emd(a, b, M, log=True) #, numIterMax=200_000)
	EKON(dd[1]['cost'])

	if False :
	  pl.figure(3)
	  pl.imshow(G0, interpolation="nearest")
	  pl.title("OT matrix G0")

	if False :
	  pl.figure(4)
	  ot.plot.plot2D_samples_mat(xs, xt, G0, c=[0.5, 0.5, 1])
	  pl.plot(xs[:, 0], xs[:, 1], "+b", label="Source samples")
	  pl.plot(xt[:, 0], xt[:, 1], "xr", label="Target samples")
	  pl.legend(loc=0)
	  pl.title("OT matrix with samples")
	return dd[1]['cost']


if False :
  xe = np.linspace(0, S, 5)
  v = [ (p, compute(x1=p)) for p in xe ]
  pl.plot(xe, [ v for p, v in v])
  pl.show()

from scipy.optimize import Bounds
EKOX(np.asarray([0, S]*6))

bounds = Bounds([0]*6, [S]*6)

x0 = np.array(np.ones(6))
x0 = np.array([0, 1, 1, 4, 3, 2])
x0 = np.array([1, 2, 3, 3, 3, 2])
x0 = np.array([0, 0, 2, 4, 4, 0])

vals, pos = [], []
EKOX(x0.shape)
def xcompute(p) :
  EKON(p)
  pos.append(p)
  r = compute(*p, draw=False)
  EKOX(r)
  vals.append(r)
  return r

#p[0], p[1], p[2], p[3], p[4], p[5], draw=False)
if False :
  res = minimize(xcompute, x0, method='nelder-mead', bounds=bounds, options={'xatol': 1e-3, 'disp': True})
  pos = np.asarray(pos)
  vals = np.asarray(vals)


if True :
  res = shgo(xcompute, bounds, workers=4)
  pos = res.x
  np.save(os.path.join(root, "pos.npy"), pos, allow_pickle=True)
  EKOX(pos)
pos = np.load(os.path.join(root, "pos.npy"), allow_pickle=True)

EKOX(pos)


T=800
margin = 30
window = tk.Tk()
#window.state('zoomed')
scale = lambda d : (d-margin) / T * S
unscale = lambda d : d / S * T + margin


window.configure(bg = 'green4')
frame = tk.Canvas(master=window, width=T+2*margin, height=T+2*margin)
#label1 = tk.Label(master=frame, text="A", bg="red")
EKOX(T//2)

for x in range(0, S+1) :
  frame.create_line(unscale(x), unscale(0), unscale(x), unscale(S), width=2, dash=10)
for y in range(0, S+1) :
  frame.create_line(unscale(0), unscale(y), unscale(S), unscale(y), width=2, dash=10)

costl = Label(window, text="cost cost ", bg='white')
costl.place(x=30, y=T-30)

frame.pack()

focus = None

def update(w) :
  xys = [ (w.winfo_x(), w.winfo_y()) for w in labels]
  xys = [ scale(e) for xy in xys for e in xy]
  
  r = compute(*xys, draw=False)
  EKOX(r)
  costl.config(text=str(r))

class Draggable():
	def __init__(self, widget, x=0, y=0):
		self.start_x = 0
		self.start_y = 0
		widget.place(x=x, y=y)
		widget.bind("<ButtonPress-1>", self.drag_start)
		widget.bind("<B1-Motion>", self.drag)

	def drag_start(self, event):
		global focus	  
		self.start_x = event.x
		self.start_y = event.y
		focus = event.widget
		
	def drag(self, event):
		delta_x = event.x - self.start_x
		delta_y = event.y - self.start_y
	
		# move the widget to the new position
		x = event.widget.winfo_x() + delta_x
		y = event.widget.winfo_y() + delta_y
		event.widget.place(x=x, y=y)
		update(event.widget)


def kp(event):
	d = {
	  "Up" : (0, -1),
	  "Down" : (0, 1),
	  "Left" : (-1, 0),
	  "Right" : (1, 0)
	  }
	dx, dy = d[event.keysym]
	x = focus.winfo_x() + dx
	y = focus.winfo_y() + dy
	focus.place(x=x, y=y)
	update(focus)	

frame.bind_all("<Left>", kp)
frame.bind_all("<Right>", kp)
frame.bind_all("<Up>", kp)
frame.bind_all("<Down>", kp)


		
def pp(x, y, tt) :
  label1 = Label(window, text=tt, bg='blue')
  Draggable(label1, x=x, y=y)
  return label1


last = pos
EKOX(last.shape)
EKOX(last.reshape(3, -1))
lll = last.reshape(3, -1)
lx = "ABC"
#labels = [ pp(10, 10, "A"), pp(T//2, 10, "B"), pp(10, T//2, "C")]
EKOX( [ (unscale(x), unscale(y), t) for (x,y),t in zip(lll, lx)])
labels = [ pp(unscale(x), unscale(y) , t) for (x,y),t in zip(lll, lx)]


window.mainloop()

