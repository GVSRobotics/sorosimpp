# 4. Python

Install the package first (see
[python/README.md](https://github.com/GVSRobotics/sorosimpp/blob/main/python/README.md)).

## A short script

`python/examples/equilibrium.py` pulls one tendon of a soft arm harder and harder, and prints
where the tip comes to rest:

```{literalinclude} ../../python/examples/equilibrium.py
:language: python
```

```bash
python python/examples/equilibrium.py
```

```text
  0 N: tip at y = -0.000 m, z = -1.511 m
100 N: tip at y =  0.057 m, z = -1.503 m
200 N: tip at y =  0.113 m, z = -1.492 m
300 N: tip at y =  0.169 m, z = -1.478 m
```

## The viewer

`python/examples/viewer.py` shows the same arm moving, in the viewer of `sorosimulate`:

```{literalinclude} ../../python/examples/viewer.py
:language: python
```

`viewer.show()` shows one pose, and `viewer.play(q, t)` plays the result of `rollout`. The
package needs the viewer's libraries when it is built: see "Viewer" in `python/README.md`.

## The notebook

`python/examples/tutorial.ipynb` loads a robot, steps it, and plots the position of its tip:

```bash
pip install jupyter matplotlib
jupyter notebook python/examples/tutorial.ipynb
```
