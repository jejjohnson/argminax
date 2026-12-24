---
title: The bottom of the valley
subtitle: "Optimisation with argminax, optimistix and optax: 47 notebooks in nine parts"
short_title: Contents of the series
description: "The contents of the optimisation tutorials for argminax: 47 notebooks in 18 chapters and nine parts, with what each chapter is, its essence, its objectives, its key equations, what runs under the hood, one way it breaks, and what has been written."
---

+++ {"part": "abstract"}

A cost is a valley.
The bottom is your answer, and how steeply the sides rise says how sure you can be of it.
This series walks down the valley, measures it once you are there, and asks how the bottom moves when the problem changes.
It uses [optimistix](https://docs.kidger.site/optimistix/) and [optax](https://optax.readthedocs.io/en/latest/) to get to the bottom, and argminax for what comes after.
The examples are earthquakes, methane, glaciers, lightning and the mixing of the ocean.
This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea.
Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.**
The 27 notebooks with a ★ are the core path, which goes from one cost to a trained model with error bars.
It can be read alone and in order.
For the rest, [Part I](#opt-part-1), [Part II](#opt-part-2) and [chapter 4](#opt-ch4) come first, and after those any part can be read on its own.

**Who does what.**
Each chapter has an *Under the hood* paragraph, which says which derivatives the method asks for and who computes them.
JAX differentiates the code you wrote.
optimistix, optax and argminax decide which derivatives to ask for, and what to solve with them.

**What the letters mean.**
[One table](#opt-symbols) holds the symbols that every chapter shares, with their shapes, and each chapter adds its own before its equations.

**Where the proofs are.**
The notebooks use an equation, show it working and then break it.
Only the Bayesian learning rule has its derivation in argminax's mathematical reference so far, and the other chapters link the nearest page in a sister library where there is one.

**Status.**
*New* means the notebook has not been written.
*Rework* means that a page exists and its material moves into the series.
A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#opt-build-list) says what is missing.
Every number under *Where it breaks* was measured, on a small version of the system it names or on the toy it describes.

(opt-levels-roles)=
## Levels and roles

The whole series is one sentence: **write down how wrong you are as a cost, walk to its lowest point, and read how sure you are off the shape of the ground.**
Every chapter opens one word of that sentence, and every notebook opens one word of its chapter.
So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.**
Level 1 runs all of it on one problem, which is what the three applications of Part IX do.
Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [1](#opt-ch1) to [3](#opt-ch3), [8](#opt-ch8) | a cost, its slope, its curvature |
| adjective | what is it like, and what does that allow? | [6](#opt-ch6) | bounded, many-valleyed |
| verb | what is done? | [9](#opt-ch9) to [11](#opt-ch11) | ask, differentiate, tune |
| adverb | how, and what could you swap? | [4](#opt-ch4), [5](#opt-ch5), [12](#opt-ch12), [13](#opt-ch13), [15](#opt-ch15) | by rough steps, from noisy slopes, without a slope |
| noun phrase | what holds the answer? | [7](#opt-ch7), [14](#opt-ch14) | a Gaussian at the bottom of the methane column's cost |
| sentence | what does the whole thing do? | [16](#opt-ch16) to [18](#opt-ch18) | the bed under a glacier, from its surface |

The adverbs show how the series is built.
Chapters [4](#opt-ch4), [5](#opt-ch5), [12](#opt-ch12), [13](#opt-ch13) and [15](#opt-ch15) all walk down the same cost, and they differ only in what each step may use: a slope, a curvature, a noisy slope or no slope at all.
So you can swap one for another and compare, which is what [18.1](#opt-ch18) does with one ocean mixing scheme.

**What you call is the main object you import, and its rung on the same ladder.**
The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used.
[14.1](#opt-ch14) is a noun phrase (the posterior), but what you call is `blr_full_rank`, a setting of the optimiser.
A name with a dot belongs to the library in front of it: JAX, optimistix or optax.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as a map from an unconstrained variable to a bounded one | noun |
| primitive | one call on it | verb |
| strategy | settings that say how to compute | adverb |
| model | an object that holds meaning and state | noun phrase |
| algorithm | a method over models, as one function | sentence |
| setup | builds a structure or a model's state once, beside the ladder | none |

A dash means that the row names no object, because the notebook needs new code (⚒), builds the idea by hand, or uses parts met before.
Where a row names several objects, the column gives the one that carries the notebook's idea.

(opt-contents)=
## Contents

The name in brackets is the [system](#opt-systems) the notebook runs on.

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists, ○ it is still to be written.

```text
L1    sentence                The bottom of the valley (47)        ★ = core path, ⚒ = needs new code
                              ├── I · One valley (3): what are you minimising, and why?
L2    noun                    │   └── 1  The cost
L3  ○ noun                    │       ├── ★ 1.1  Where was the earthquake? Four unknowns, one cost, one lowest point  [earthquake]
L3  ◐ noun                    │       ├── ★ 1.2  Where the cost comes from: what you measured, what you believed  [methane column]
L3  ○ noun                    │       └── ★ 1.3  Four problems, one family: minimise, least squares, root, fixed point  [glacier bed]
                              ├── II · The machinery (7): how does a computer feel the slope?
L2    noun                    │   ├── 2  First derivatives
L3  ○ noun                    │   │   ├── ★ 2.1  Gradient, Jacobian, Hessian: what each one is, its shape, and how to check it  [earthquake]
L3  ○ verb         primitive  │   │   ├── ★ 2.2  Push forward, pull back: JVP, VJP, and what JAX does with your code  [methane column]
L3  ○ noun         primitive  │   │   ├── ★ 2.3  The adjoint: the transpose you never write down, and the test that proves it  [emission map]
L3  ○ verb         setup      │   │   ├── ★ 2.4  Write the push yourself: custom_jvp  [earthquake]
L3  ○ verb         setup      │   │   └──   2.5  Write the pull yourself: custom_vjp  [glacier bed]
L2    noun                    │   └── 3  Second derivatives
L3  ○ adverb                  │       ├── ★ 3.1  Curvature without a matrix: the Hessian times a vector  [glacier bed]
L3  ○ noun                    │       └── ★ 3.2  Five cheap Hessians: Gauss–Newton, Fisher, secant, low-rank, diagonal  [methane column]
                              ├── III · Where is the bottom? (12): how do you get there, and what gets in the way?
L2    adverb                  │   ├── 4  Every solver answers three questions: which way, how far, and what do you remember?
L3  ○ adverb                  │   │   ├── ★ 4.1  Follow the slope: step size, line search, and long thin valleys  [earthquake]
L3  ○ adverb                  │   │   ├──   4.2  Feel the curve: Newton, BFGS, L-BFGS, and mixing your own  [earthquake]
L3  ○ adverb       strategy   │   │   ├── ★ 4.3  Use the sum of squares: Gauss–Newton, Levenberg–Marquardt, trust regions  [methane column]
L3  ○ verb                    │   │   └── ★ 4.4  Inside the loop: step it yourself, watch it, stop it, pick it up again  [earthquake]
L2    adverb                  │   ├── 5  Make it work
L3  ○ adverb       strategy   │   │   ├── ★ 5.1  One push, one pull, repeat: conjugate gradients inside Gauss–Newton  [glacier bed]
L3  ○ adverb       primitive  │   │   ├──   5.2  Few data, many unknowns: solve on the small side  [emission map]
L3  ○ adverb                  │   │   ├──   5.3  Loops that settle: Picard, and learning from past steps (Anderson)  ⚒  [glacier bed]
L3  ○ verb                    │   │   └── ★ 5.4  Did it work? Which solver, when to stop, and what to try when it fails  [methane column]
L2    adjective               │   └── 6  Awkward valleys
L3  ○ adjective    structure  │       ├── ★ 6.1  Stay inside the walls: change the variable, or step and project back  [glacier bed, emission map]
L3  ○ adjective               │       ├──   6.2  Rules that tie unknowns together: multipliers and quadratic programs  ⚒  [emission map]
L3  ○ adjective               │       ├──   6.3  Corners in the cost: outliers, mostly-zero answers, proximal steps  ⚒  [earthquake, emission map]
L3  ○ adjective               │       └──   6.4  More than one valley: many starts  ⚒  [earthquake]
                              ├── IV · How sharp is it? (4): how sure can you be?
L2    noun phrase             │   ├── 7  A Gaussian at the bottom
L3  ◐ noun phrase  model      │   │   ├── ★ 7.1  Curvature is certainty: the Laplace approximation  [methane column]
L3  ○ verb         primitive  │   │   ├──   7.2  Too big to invert: variances, leading directions, draws  [glacier bed]
L3  ○ adjective    primitive  │   │   └── ★ 7.3  When the valley isn't a bowl: what Laplace gets wrong  [earthquake]
L2    noun                    │   └── 8  Counts, not measurements
L3  ○ noun phrase  algorithm  │       └──   8.1  A smooth field under counts: Newton to the mode, and Gaussian sites  [lightning]
                              ├── V · What did the data tell you? (2): and what did you already believe?
L2    verb                    │   └── 9  Data or prior?
L3  ◐ verb         primitive  │       ├── ★ 9.1  Averaging kernels and degrees of freedom  [methane column]
L3  ○ verb         primitive  │       └──   9.2  Information, evidence, and how strong the prior should be  [methane column]
                              ├── VI · How does the bottom move? (5): what if the problem changes a little?
L2    verb                    │   ├── 10 Differentiate the answer
L3  ◐ adverb       strategy   │   │   ├── ★ 10.1 One more solve: the implicit function theorem, for any solver with an optimality condition  [methane column]
L3  ○ adverb       strategy   │   │   └── ★ 10.2 Four ways back through a loop: unroll, checkpoint, last few steps, implicit  [glacier bed]
L2    verb                    │   └── 11 A valley inside a valley: bilevel optimisation
L3  ○ verb         primitive  │       ├── ★ 11.1 Two costs, two sets of unknowns: let held-out data set the prior  [glacier bed]
L3  ○ adverb       setup      │       ├──   11.2 When the inner solve isn't finished: warm starts, cheap gradients, and samplers  [glacier bed]
L3  ○ noun         primitive  │       └──   11.3 Many inner problems, one outer: learn a prior shared by every pixel  [methane column]
                              ├── VII · Never reaching the bottom (9): what if you train instead of solve?
L2    adverb                  │   ├── 12 Noisy slopes
L3  ○ adverb                  │   │   └── ★ 12.1 A handful of data at a time: why the slope is noisy, and what that changes  [ocean mixing]
L2    adverb                  │   ├── 13 Optax: small parts that snap together
L3  ○ noun                    │   │   ├── ★ 13.1 Two functions and a memory: init, update, and what is in the state  [ocean mixing]
L3  ○ adverb       setup      │   │   ├── ★ 13.2 Build Adam from parts: chains, and why the order matters  [ocean mixing]
L3  ○ adverb       setup      │   │   ├──   13.3 Settings that move: schedules, warm-up, and changing them mid-run  [ocean mixing]
L3  ○ adverb       setup      │   │   ├──   13.4 Different rules for different parameters: groups, masks, freezing  [ocean mixing]
L3  ○ adverb       strategy   │   │   ├──   13.5 Guard rails: clipping, bad steps, adding up small batches, averaged weights  [ocean mixing]
L3  ○ adverb       strategy   │   │   └── ★ 13.6 Write your own part: preconditioning and natural gradients as a transform  [ocean mixing]
L2    noun phrase             │   └── 14 A Gaussian in the memory
L3  ◐ noun phrase  strategy   │       ├── ★ 14.1 The Bayesian learning rule: full, low-rank, diagonal, and IVON for a network  [ocean mixing]
L3  ○ adverb       primitive  │       └──   14.2 Solved or trained? One problem, both ways  [ocean mixing]
                              ├── VIII · No slope (2): what if you can only run the model and look?
L2    adverb                  │   └── 15 Ask, then choose
L3  ○ adverb       strategy   │       ├──   15.1 Search without gradients, or smooth the steps with noise  [earthquake]
L3  ◐ adverb       model      │       └── ★ 15.2 Twelve runs and no more: Bayesian optimisation  [ocean mixing]
                              └── IX · Put it to work (3): does it hold up on a real problem?
L1    sentence                    ├── 16 Atmosphere
L1  ○ sentence                    │   └──   16.1 Methane over a whole swath, with error bars you can check  [methane column]
L1    sentence                    ├── 17 Ice
L1  ○ sentence                    │   └──   17.1 The bed under a glacier, from its surface  [glacier bed]
L1    sentence                    └── 18 Ocean
L1  ○ sentence                        └──   18.1 Tuning a mixing scheme: three ways to spend the same budget  [ocean mixing]
```

(opt-systems)=
## The systems

Every example is something in nature that people really do fit models to.
Each one is small enough to run in a notebook, and each is here for a different kind of valley.

| System | What you would see | Why it is here |
| --- | --- | --- |
| Earthquake | when the shaking arrived at eight stations | four unknowns, and a long thin valley between depth and start time |
| Methane column | sunlight absorbed along one line of sight | a sum of squares with a prior, and more layers than the data can tell apart |
| Glacier bed | how fast the surface of the ice moves | hundreds of unknowns that must stay positive, and ice that thins as it flows faster |
| Emission map | gas at a few sensors as the wind turns | many more unknowns than data, most of them zero, none of them negative |
| Lightning | strikes counted along a line | counts, with more zeros than anything else |
| Ocean mixing | how fast heat moves down through the upper ocean | thousands of noisy samples, a scheme to train, and a model to run only twelve times |

(opt-symbols)=
## The symbols

These keep one meaning through the whole series.
A bold small letter is a vector, a bold capital is a matrix, and $D$ counts the entries: $D_x$ unknowns, $D_y$ data, $D_r$ residuals and $D_\theta$ parameters.
Each chapter defines what it adds before its equations.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $\vect{x}$, $\hat{\vect{x}}$ | $(D_x,)$ | the unknowns, and their value at the bottom of the valley |
| $\vect{x}^{(i)}$ | $(D_x,)$ | the unknowns after $i$ steps of a solver |
| $\vect{y}$ | $(D_y,)$ | the data |
| $h(\vect{x})$ | $(D_y,)$ | the data that the model predicts from $\vect{x}$ |
| $\mathcal{J}(\vect{x})$ | a number | the cost |
| $\vect{r}(\vect{x})$ | $(D_r,)$ | the residuals, each divided by its standard deviation |
| $\gmat{\Sigma}_\varepsilon$ | $(D_y, D_y)$ | the covariance of the noise in the data |
| $\gvect{\mu}_x$, $\gmat{\Sigma}_x$ | $(D_x,)$, $(D_x, D_x)$ | the prior mean and covariance: what you believed before the data |
| $\gmat{\Sigma}_{x \mid y}$, $\gmat{\Lambda}_{x \mid y}$ | $(D_x, D_x)$ | the covariance after the data, and its inverse, the precision |
| $\nabla \mathcal{J}$, $\nabla^2 \mathcal{J}$ | $(D_x,)$, $(D_x, D_x)$ | the slope of the cost, and its curvature (the Hessian) |
| $\mat{J}_r = \partial \vect{r} / \partial \vect{x}$ | $(D_r, D_x)$ | the Jacobian of the residuals |
| $\mat{H} = \partial h / \partial \vect{x}$ | $(D_y, D_x)$ | the Jacobian of the model |
| $\gvect{\delta}$, $\alpha$ | $(D_x,)$, a number | a direction to step in, and how far |
| $\gvect{\theta}$ | $(D_\theta,)$ | parameters: the settings of a problem, or the weights of a model in training |
| $\mat{I}$ | square | the identity matrix |

$\Vert \cdot \Vert$ is the length of a vector, $\odot$ multiplies entry by entry, $\mathbb{E}$ is an average over random draws, and $\mathcal{N}(\gvect{\mu}, \gmat{\Sigma})$ is a Gaussian with that mean and covariance.
With a prior in the cost, the residuals hold the data first and the prior after them, so $D_r = D_y + D_x$.

(opt-course)=
## The series

**What it is.**
Everything here comes from one picture: a cost, its lowest point, and the shape of the ground around it.
Parts I and II set up the cost and the machinery that feels its slope.
Part III gets you to the bottom.
Parts IV, V and VI stay there and ask how sharp it is, how much of it came from the data, and how it moves.
Part VII is for problems that never reach the bottom, where a model trains on a little data at a time.
Part VIII is for problems with no slope at all, and Part IX puts the pieces together on three larger problems.

**The essence.** Finding the minimum is half the job, and the ground around it is the other half.

**Objectives.** By the end of the series you can:
- write a cost for a real measurement, and say what every term believes;
- choose a solver by asking which way it goes, how far, and what it remembers;
- follow a derivative through JAX, through your own rule and through a solver;
- put an error bar on an answer, and say when not to trust it;
- build an optimiser from parts, and read a Gaussian out of its memory;
- spend a small budget of expensive runs well.

(opt-part-1)=
## Part I · One valley

*What are you minimising, and why?*

**What it is.**
One chapter sets the scene for the whole series.
It starts with a problem small enough to draw, shows where the cost comes from, and then puts four kinds of problem into one family.

**The essence.** The cost is where you say what you know, and the solver only reads it.

**Objectives.** By the end of the part you can:
- turn a question about the world into a cost;
- say what its lowest point means;
- recognise the same problem in four different forms.

(opt-ch1)=
### 1 · The cost

**Level 2 · noun.** The cost, which says how wrong you are.

**ELI5.**
A firework goes off somewhere in town, and you want to know where.
You ring eight friends and ask each one when they heard the bang.
You point at a spot on the map, work out when each friend should have heard it, and add up how wrong you are.
Then you point somewhere else and try again.
The best spot is the one where the total is smallest.

**What it is.**
The first notebook locates an earthquake from the times its waves arrived, with four unknowns and a cost you can draw.
The second asks where such a cost comes from, and finds two kinds of term: what you measured and what you believed before you measured.
The third steps back.
A minimum, a least-squares fit, the root of an equation and a loop that settles are four views of the same problem, and it pays to be able to change view.

**The essence.** Each term of the cost says how wrong you would be, in units of how wrong you expect to be.

**Objectives.** By the end of the chapter you can:
- write the cost of a measurement, and draw the valley it makes;
- read a cost as a probability, with the noise and the prior in it;
- turn a minimum into a root, and a root into a fixed point.

**Symbols.** $\vect{s}$ is where the earthquake happened, $(3,)$ in km, and $t_0$ is when, in seconds, so $\vect{x}$ has four entries.
$\vect{s}_i$ is the place of station $i$, $(3,)$, $v$ is the speed of the wave, and $\sigma_i$ is the standard deviation of the noise in $y_i$.
$F$ and $T$ are functions that take $D_x$ numbers and return $D_x$ numbers.

**Key equations**
- Arrival time: $h_i(\vect{x}) = t_0 + \Vert \vect{s}_i - \vect{s} \Vert / v$, for a station at $\vect{s}_i$, a wave speed $v$ and the unknowns $\vect{x} = (\vect{s}, t_0)$: where and when
- The cost: $\mathcal{J}(\vect{x}) = \frac{1}{2} \Vert \vect{r}(\vect{x}) \Vert^2$, with the residuals $r_i = (h_i(\vect{x}) - y_i) / \sigma_i$
- With a prior: $\mathcal{J}(\vect{x}) = \frac{1}{2} \Vert \gmat{\Sigma}_\varepsilon^{-1/2} (h(\vect{x}) - \vect{y}) \Vert^2 + \frac{1}{2} \Vert \gmat{\Sigma}_x^{-1/2} (\vect{x} - \gvect{\mu}_x) \Vert^2$
- As a probability: $p(\vect{x} \mid \vect{y}) \propto e^{-\mathcal{J}(\vect{x})}$, so the lowest point is the most probable one
- A minimum is a root: $\nabla \mathcal{J}(\hat{\vect{x}}) = \vect{0}$
- A root is a fixed point: $F(\hat{\vect{x}}) = \vect{0}$ exactly when $\hat{\vect{x}} = T(\hat{\vect{x}})$ for $T(\vect{x}) = \vect{x} + F(\vect{x})$

**Under the hood.** Nothing but the model: the cost is one run and a sum.
The four views are four functions in optimistix, `minimise`, `least_squares`, `root_find` and `fixed_point`, and they share one calling convention, `fn(x, args)`.

**Derivations.** argminax: [quickstart](../guide/quickstart.md). vardax: [problem setting](https://jejjohnson.github.io/vardax/problem-setting/).

**Where it breaks.** With every station at least 60 km away, you can push the earthquake 5 km deeper and start it 0.1 s earlier, and no arrival changes by more than 0.03 s.
Clocks that are good to 0.1 s can't see the difference.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 ★ | Where was the earthquake? Four unknowns, one cost, one lowest point | noun | — | earthquake | residuals, a cost you can draw, depth against start time | new |
| 1.2 ★ | Where the cost comes from: what you measured, what you believed | noun | — | methane column | noise, prior, the most probable state, units of surprise | rework, [quickstart](../guide/quickstart.md) |
| 1.3 ★ | Four problems, one family: minimise, least squares, root, fixed point | noun | — | glacier bed | changing view, the four calls in optimistix, when a view helps | new |

(opt-part-2)=
## Part II · The machinery

*How does a computer feel the slope?*

**What it is.**
Every solver in this series lives on derivatives, and almost none of them ever builds the matrix you would write on paper.
This part opens the box.
It shows what each derivative is, how JAX computes it from your code, how to write your own rule when JAX needs help, and how to have curvature without a table of numbers.
Nothing here minimises anything yet.

**The essence.** You rarely need the matrix, only what it does to a vector.

**Objectives.** By the end of the part you can:
- say which derivative a method needs, and what it costs;
- compute it from products, and test it;
- write your own rule, and know what it rules out.

(opt-ch2)=
### 2 · First derivatives

**Level 2 · noun.** The slope, pushed forward or pulled back.

**ELI5.**
You are in the fog on a hillside and can't see a thing.
You can still shuffle a foot forward and feel whether the ground goes up.
One shuffle tells you about one direction, so a map of the slope in every direction would take a lot of shuffling.
There is also a trick that works backwards: start from the height you are standing at, and ask which of all your past moves put you there.
That one question gives you every direction at once.

**What it is.**
The first notebook names the objects, gives each one its shape and checks it with small steps.
The second shows the two moves JAX is built from: push a small change forwards through the code, or pull a sensitivity backwards through it.
The third is about the second move, which is called the adjoint, and the one-line test that proves you have it right.
The last two are for when the automatic answer is not good enough.
With `custom_jvp` you write the push and JAX works out the pull.
With `custom_vjp` you write the pull, and the push is gone.

**The essence.** Pushing costs one pass per input and pulling costs one pass per output, and a cost has only one output.

**Objectives.** By the end of the chapter you can:
- give the shape of a gradient, a Jacobian and a Hessian, and check each one;
- choose between forward and reverse mode by counting inputs and outputs;
- test an adjoint with two random vectors;
- write a rule with `custom_jvp` or `custom_vjp`, and say which solvers still work after it.

**Symbols.** $\vect{v}$ is any direction among the unknowns, $(D_x,)$, and $\vect{w}$ is any weighting of the residuals, $(D_r,)$.
$\mat{J}_1$ and $\mat{J}_2$ are the Jacobians of two steps that run one after the other, and their shapes fit: the columns of $\mat{J}_2$ match the rows of $\mat{J}_1$.
$\epsilon$ is a small number.

**Key equations**
- The shapes: $\nabla \mathcal{J} \in \mathbb{R}^{D_x}$, $\mat{J}_r = \partial \vect{r} / \partial \vect{x} \in \mathbb{R}^{D_r \times D_x}$ and $\nabla^2 \mathcal{J} \in \mathbb{R}^{D_x \times D_x}$
- Push forward (JVP): $\vect{v} \mapsto \mat{J}_r \vect{v}$, one pass for each input direction
- Pull back (VJP): $\vect{w} \mapsto \mat{J}_r^\top \vect{w}$, one pass for each output direction
- The chain, for two steps: $\mat{J} = \mat{J}_2 \mat{J}_1$, so a push runs $\mat{J}_2 (\mat{J}_1 \vect{v})$ and a pull runs $\mat{J}_1^\top (\mat{J}_2^\top \vect{w})$
- The gradient of a least-squares cost is one pull: $\nabla \mathcal{J} = \mat{J}_r^\top \vect{r}$
- The adjoint test: $\vect{w}^\top (\mat{J}_r \vect{v}) = (\mat{J}_r^\top \vect{w})^\top \vect{v}$, for any $\vect{v}$ and $\vect{w}$
- A check with small steps: $(\mathcal{J}(\vect{x} + \epsilon \vect{v}) - \mathcal{J}(\vect{x} - \epsilon \vect{v})) / 2 \epsilon = \nabla \mathcal{J}^\top \vect{v} + O(\epsilon^2)$

**Under the hood.** This chapter is all JAX: `jvp`, `vjp`, `linearize` and `linear_transpose`.
A push keeps nothing, and a pull has to store or recompute what happened on the way.
`grad` is a pull from a single output.

**Derivations.** vardax: [adjoint methods](https://jejjohnson.github.io/vardax/adjoint-methods/). integrix: [adjoints](https://jejjohnson.github.io/integrix/adjoints/). JAX: [the autodiff cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html), [custom derivative rules](https://docs.jax.dev/en/latest/notebooks/Custom_derivative_rules_for_Python_code.html).

**Where it breaks.** Put the first guess for the earthquake exactly at a station, and the gradient of the distance is NaN.
Guarding the distance with `jnp.where` still gives NaN.
A model with a `custom_vjp` fits with BFGS, and the same model raises a `TypeError` in Gauss–Newton with conjugate gradients, which needs the push.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2.1 ★ | Gradient, Jacobian, Hessian: what each one is, its shape, and how to check it | noun | — | earthquake | shapes, by hand against JAX, the best small step | new |
| 2.2 ★ | Push forward, pull back: JVP, VJP, and what JAX does with your code | verb | `jax.vjp` (primitive) | methane column | tracing, the chain rule in two orders, time and memory | new |
| 2.3 ★ | The adjoint: the transpose you never write down, and the test that proves it | noun | `jax.linear_transpose` (primitive) | emission map | a plume backwards, the dot-product test, `linear_transpose` | new |
| 2.4 ★ | Write the push yourself: `custom_jvp` | verb | `jax.custom_jvp` (setup) | earthquake | NaN at a corner, a closed form, JAX transposes it for you | new |
| 2.5 | Write the pull yourself: `custom_vjp` | verb | `jax.custom_vjp` (setup) | glacier bed | a model from outside JAX, its own adjoint, the solvers you lose | new |

(opt-ch3)=
### 3 · Second derivatives

**Level 2 · noun.** The curvature, one direction at a time.

**ELI5.**
Still in the fog, you now want to know the shape of the ground and not just its tilt.
Is this a bowl, a long gutter or the top of a saddle?
You can find out by feeling the tilt here, taking one step and feeling it again.
A full survey would need a step in every direction, and there might be a million of them.
Most of the time, though, you only care about the direction you are about to walk in.

**What it is.**
The first notebook gets curvature along one direction at a time, for the price of a few gradients.
The second compares the cheap stand-ins that every fast method uses in place of the true Hessian.
There are five of them, they are often called by each other's names, and they agree in some places and are badly wrong in others.

**The essence.** Curvature along one direction is cheap, and most approximations differ in which directions they bother with.

**Objectives.** By the end of the chapter you can:
- multiply by a Hessian without building it;
- split the true curvature into the part Gauss–Newton keeps and the part it drops;
- pick a stand-in, and say where it goes wrong.

**Symbols.** $\vect{v}$ is any direction, $(D_x,)$, and $\vect{g}_y$ is the gradient of the data's part of the cost, without the prior, $(D_x,)$.
$\mat{B}$ is a running guess of the Hessian, $(D_x, D_x)$.
$\mat{U}$ holds $K$ directions, $(D_x, K)$, and $\vect{d}$ holds one number for each unknown, $(D_x,)$.

**Key equations**
- Hessian times a vector: $\nabla^2 \mathcal{J} \vect{v} = \frac{\mathrm{d}}{\mathrm{d} \epsilon} \nabla \mathcal{J}(\vect{x} + \epsilon \vect{v})$ at $\epsilon = 0$, a push through a pull
- What Gauss–Newton drops: $\nabla^2 \mathcal{J} = \mat{J}_r^\top \mat{J}_r + \sum_i r_i \nabla^2 r_i$, where the last sum is dropped
- Gauss–Newton times a vector: $\mat{J}_r^\top (\mat{J}_r \vect{v})$, one push and one pull
- Fisher: $\mathbb{E}_{\vect{y}}[\vect{g}_y \vect{g}_y^\top]$ for data drawn from the model, which equals $\mat{H}^\top \gmat{\Sigma}_\varepsilon^{-1} \mat{H}$ when the noise is Gaussian; add the prior's $\gmat{\Sigma}_x^{-1}$ to get the whole $\mat{J}_r^\top \mat{J}_r$
- The squared gradient: $\vect{g}_y \vect{g}_y^\top$ for the data you have, which is not the Fisher matrix
- A secant pair: $\mat{B} \gvect{\delta} = \nabla \mathcal{J}(\vect{x} + \gvect{\delta}) - \nabla \mathcal{J}(\vect{x})$, the rule behind BFGS
- Low rank and diagonal: $\mat{U} \mat{U}^\top + \mathrm{diag}(\vect{d})$, which keeps a few directions and the axes

**Under the hood.** JAX supplies the two products, and lineax wraps them as an operator with a name and a tag.
argminax's `gauss_newton` returns the curvature in that form.
In its training rules the option `"ggn"` means the squared gradient $\vect{g} \vect{g}^\top$, where $\vect{g}$ is the gradient you pass in, and not $\mat{J}_r^\top \mat{J}_r$.

**Derivations.** argminax: [curvature estimates](../math/bayesian_learning_rule.md). vardax: [posterior covariance](https://jejjohnson.github.io/vardax/posterior-covariance/).

**Where it breaks.** At the best location of the earthquake the error bar on its depth is 2.1 km, from the true Hessian and from Gauss–Newton alike.
The squared gradients of the eight arrivals, added up, give 48 km.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 3.1 ★ | Curvature without a matrix: the Hessian times a vector | adverb | — | glacier bed | a push through a pull, three orders, curvature as an operator | new |
| 3.2 ★ | Five cheap Hessians: Gauss–Newton, Fisher, secant, low-rank, diagonal | noun | — | methane column | what each one keeps, near and far from the bottom, three things called Fisher | new |

(opt-part-3)=
## Part III · Where is the bottom?

*How do you get there, and what gets in the way?*

**What it is.**
This is the part about solvers.
It starts with the three questions that every solver answers, and uses them in place of a list of names.
Then it makes a solver work on a problem with hundreds of unknowns, and teaches you to tell when it has failed.
The last chapter is for valleys with fences, corners and more than one bottom.

**The essence.** A solver is a direction, a distance and a memory.

**Objectives.** By the end of the part you can:
- describe any solver by its three choices, and swap one of them;
- run Gauss–Newton with no matrix in memory;
- read a failed solve, and know what to try next;
- keep an answer inside its limits.

(opt-ch4)=
### 4 · Which way, how far, and what do you remember?

**Level 2 · adverb.** By a direction, a distance and a memory.

**ELI5.**
You want to get down the mountain in the fog, to the hut at the bottom.
The simplest plan is to feel which way is down, take a step and feel again.
In a long narrow gully that plan is hopeless, because the steepest way down is across the gully and not along it.
So you zigzag from wall to wall and hardly get anywhere.
A better walker remembers the last few steps, notices the zigzag, and turns to walk along the gully.

**What it is.**
A solver has to decide which way to go, how far to go, and what to keep in mind for the next step.
optimistix turns the first two into parts that you can swap, and optax is built around the third.
The first notebook follows the slope, the second bends the direction with curvature, and the third uses the fact that most costs are a sum of squares.
The fourth opens the loop itself: what the state holds, how to take one step by hand, and how to stop and carry on later.

**The essence.** Learn the three choices, and the names of the solvers take care of themselves.

**Objectives.** By the end of the chapter you can:
- say why plain descent is slow, and speed it up by changing units;
- read BFGS, L-BFGS, Gauss–Newton and Levenberg–Marquardt as combinations;
- build a new solver from a direction and a step rule;
- step a solver yourself, and look at its state.

**Symbols.** $\kappa(\cdot)$ is the condition number of a matrix, its largest eigenvalue over its smallest.
$\beta \ge 0$ is the damping, a number.
$m(\gvect{\delta})$ is the cost that a bowl fitted at $\vect{x}$ predicts after the step $\gvect{\delta}$, and $\rho$ is a number.

**Key equations**
- One step: $\vect{x}^{(i+1)} = \vect{x}^{(i)} + \alpha \gvect{\delta}$, with a direction $\gvect{\delta}$ and a distance $\alpha$
- Down the slope: $\gvect{\delta} = -\nabla \mathcal{J}$, where the steps to converge grow with the condition number $\kappa(\nabla^2 \mathcal{J})$
- Newton: $\nabla^2 \mathcal{J} \gvect{\delta} = -\nabla \mathcal{J}$
- Gauss–Newton: $\mat{J}_r^\top \mat{J}_r \gvect{\delta} = -\mat{J}_r^\top \vect{r}$
- Levenberg–Marquardt: $(\mat{J}_r^\top \mat{J}_r + \beta \mat{I}) \gvect{\delta} = -\mat{J}_r^\top \vect{r}$, from Gauss–Newton at $\beta = 0$ to a short step down the slope for large $\beta$
- A good enough step (Armijo): $\mathcal{J}(\vect{x} + \alpha \gvect{\delta}) \le \mathcal{J}(\vect{x}) + c \alpha \nabla \mathcal{J}^\top \gvect{\delta}$, with a small $c \in (0, 1)$
- Trust: $\rho = (\mathcal{J}(\vect{x}) - \mathcal{J}(\vect{x} + \gvect{\delta})) / (m(\vect{0}) - m(\gvect{\delta}))$, the drop you got over the drop the model $m$ promised

**Under the hood.** Descent asks for one pull per step, and so does BFGS, which guesses the curvature from the gradients it has seen.
Gauss–Newton needs the push as well.
Every optimistix solver has the same inside: `init`, `step`, `terminate` and `postprocess`, with a state that you can print.

**Derivations.** optimistix: [searches and descents](https://docs.kidger.site/optimistix/api/searches/introduction/), [stepping through a solve](https://docs.kidger.site/optimistix/examples/interactive/). vardax: [3DVar](https://jejjohnson.github.io/vardax/threedvar/).

**Where it breaks.** Plain descent needs 17,000 steps to place the earthquake within 100 m of the answer, and Levenberg–Marquardt needs 14.
Measure the start time in kilometres (multiply it by the wave speed), and plain descent needs 700.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 4.1 ★ | Follow the slope: step size, line search, and long thin valleys | adverb | — | earthquake | zigzag, condition number, changing units, momentum | new |
| 4.2 | Feel the curve: Newton, BFGS, L-BFGS, and mixing your own | adverb | — | earthquake | secant pairs, saddles, a direction and a search, a solver of your own | new |
| 4.3 ★ | Use the sum of squares: Gauss–Newton, Levenberg–Marquardt, trust regions | adverb | `optimistix.LevenbergMarquardt` (strategy) | methane column | damping, promised against real drop, when the dropped term matters | new, on optimistix's `LevenbergMarquardt` |
| 4.4 ★ | Inside the loop: step it yourself, watch it, stop it, pick it up again | verb | — | earthquake | the state, one step by hand, the best point so far, warm starts | new |

(opt-ch5)=
### 5 · Make it work

**Level 2 · adverb.** By rough steps, taken cheaply and checked.

**ELI5.**
Now the mountain has five hundred directions instead of two.
Working out the perfect step would take all day, and by then you could have taken twenty good ones.
So you settle for a decent step, quickly, and correct it with the next one.
You also need a rule for when to stop, because in the fog a flat ledge feels just like the bottom.
And you need a plan for the days when you end up somewhere silly.

**What it is.**
The first notebook takes Gauss–Newton steps without ever building a matrix, by running conjugate gradients on one push and one pull.
The second turns the problem around when there are many unknowns and few data, and solves the small system.
The third is about loops that settle, which is how glaciologists have solved for flowing ice for decades.
The last is practical: which solver to start with, what the tolerances mean, how to read a failure, and how to run a thousand solves at once when three of them fail.

**The essence.** A rough step taken now beats a perfect step taken later, as long as you can tell when it was too rough.

**Objectives.** By the end of the chapter you can:
- run Gauss–Newton on hundreds of unknowns with nothing but products;
- choose the smaller of two equivalent systems;
- turn a nonlinear equation into a loop, and say how fast it settles;
- check a solve before you use its answer.

**Symbols.** $\vect{v}$ is any direction among the unknowns, $(D_x,)$, and $\beta$ and $\kappa$ are the damping and the condition number of [chapter 4](#opt-ch4).
$\vect{z}$ is the unknown in easier coordinates, $(D_x,)$.
$\mat{H}$ is taken at $\vect{x}^{(i)}$, and $\vect{d}$ is the data minus what the model, made linear there, predicts for the prior mean, $(D_y,)$.
$\mat{A}(\vect{x})$ is a matrix that depends on the answer, $(D_x, D_x)$, and $\vect{b}$ is a fixed right-hand side, $(D_x,)$.
$T$ is one round of a loop, from $D_x$ numbers to $D_x$ numbers, $\lambda$ is an eigenvalue of its Jacobian, and $w_j$ is the weight of the round $j$ steps back.

**Key equations**
- One iteration of the inner solve: $\vect{v} \mapsto \mat{J}_r^\top (\mat{J}_r \vect{v}) + \beta \vect{v}$, a push and a pull
- Steps of conjugate gradients: about $\sqrt{\kappa}$, for a condition number $\kappa$
- Easier coordinates: $\vect{x} = \gvect{\mu}_x + \gmat{\Sigma}_x^{1/2} \vect{z}$, after which the prior term is $\frac{1}{2} \Vert \vect{z} \Vert^2$
- The small side: $\vect{x}^{(i+1)} = \gvect{\mu}_x + \gmat{\Sigma}_x \mat{H}^\top (\mat{H} \gmat{\Sigma}_x \mat{H}^\top + \gmat{\Sigma}_\varepsilon)^{-1} \vect{d}$, a system of size $D_y$ and not $D_x$, with $\vect{d} = \vect{y} - h(\vect{x}^{(i)}) + \mat{H} (\vect{x}^{(i)} - \gvect{\mu}_x)$
- Picard: freeze the part that depends on the answer, solve, and repeat, $\mat{A}(\vect{x}^{(i)}) \vect{x}^{(i+1)} = \vect{b}$
- How fast a loop settles: the error shrinks by the largest $\vert \lambda \vert$ of $\partial T / \partial \vect{x}$ at each round
- Anderson: $\vect{x}^{(i+1)} = \sum_j w_j T(\vect{x}^{(i-j)})$ with $\sum_j w_j = 1$, the mix of past rounds that leaves the least error

**Under the hood.** `GaussNewtonCG` asks JAX for one push and one pull at every inner step, and stops after `max_cg_steps`.
`dual_solve` does the same on the side of the data.
With `throw=False` a failed solve returns its last point together with a `result` that you have to read.

**Derivations.** vardax: [incremental 4DVar](https://jejjohnson.github.io/vardax/incremental-4dvar/), [OI and BLUE](https://jejjohnson.github.io/vardax/oi-blue/). optimistix: [how to choose a solver](https://docs.kidger.site/optimistix/how-to-choose/).

**Where it breaks.** Start an ice stream at 10 m per year everywhere, when the answer is 785.
Newton's method runs away from that start, and after 60 steps its residual is 900 times what it was after one.
Picard's loop gets there from the same start, in 50 rounds.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 ★ | One push, one pull, repeat: conjugate gradients inside Gauss–Newton | adverb | `GaussNewtonCG` (strategy) | glacier bed | inexact steps, a budget, whitened unknowns | new, on `GaussNewtonCG`, `TolerantLinearSolver` |
| 5.2 | Few data, many unknowns: solve on the small side | adverb | `dual_solve` (primitive) | emission map | the dual system, when it pays, linearise again | new, on `dual_solve`, `incremental_dual_solve` |
| 5.3 ⚒ | Loops that settle: Picard, and learning from past steps (Anderson) | adverb | — | glacier bed | contraction, Picard against Newton, mixing past rounds | new, needs code |
| 5.4 ★ | Did it work? Which solver, when to stop, and what to try when it fails | verb | — | methane column | a table to choose from, tolerances, `RESULTS`, one bad pixel in a thousand | new |

(opt-ch6)=
### 6 · Awkward valleys

**Level 2 · adjective.** Bounded, tied together, cornered or many-valleyed: what a cost can be like.

**ELI5.**
The lowest point of the valley is on the other side of a fence, and you are not allowed over it.
You could pretend the fence isn't there, walk to the bottom, and then go back to the nearest point on your side.
That is rarely the best spot on your side.
It is better to know about the fence from the start and walk along it.
And if there are several valleys, the one you end up in depends on where you began.

**What it is.**
The first notebook keeps an answer inside simple limits in two ways, by changing the variable or by stepping and then projecting back.
The second handles rules that tie several unknowns together, such as a total that is known.
The third is for costs with a corner in them, which is what you get when you forgive outliers or ask for an answer that is mostly zero.
The fourth starts from many places, and asks what to do with the different answers.

**The essence.** Put the rule into the problem, and don't repair the answer afterwards.

**Objectives.** By the end of the chapter you can:
- keep a thickness positive by changing the variable, and say what that does to the prior;
- project onto a box, a ball or a budget, and know when that is enough;
- read a multiplier as the price of a rule;
- fit data with outliers, and find the few sources that matter;
- run many starts together, and compare what they found.

**Symbols.** $\vect{u}$ is the new variable, $(D_x,)$, and the exponential acts on each entry.
$\mathcal{C}$ is the set of allowed points.
$c(\vect{x})$ is a rule that returns one number, and $\lambda$ is its price, also a number.
$f$ and $g$ are the smooth part of the cost and the part with a corner, and in the shrinking $\lambda \ge 0$ is the weight of the corner.
In the last line $r$ is one residual, and $c > 0$ is the size beyond which it counts as an outlier.

**Key equations**
- Change the variable: $\vect{x} = e^{\vect{u}}$, then minimise over $\vect{u}$ with no limits
- Step, then project: $\vect{x}^{(i+1)} = \mathrm{proj}_{\mathcal{C}}(\vect{x}^{(i)} - \alpha \nabla \mathcal{J})$, where $\mathrm{proj}_{\mathcal{C}}$ gives the nearest allowed point
- A rule $c(\vect{x}) = 0$: $\nabla \mathcal{J}(\hat{\vect{x}}) + \lambda \nabla c(\hat{\vect{x}}) = \vect{0}$, where the multiplier $\lambda$ is the price of the rule
- A limit $c(\vect{x}) \le 0$: the same, with $\lambda \ge 0$ and $\lambda c(\hat{\vect{x}}) = 0$, so a limit you don't touch costs nothing
- Step, then shrink: $\vect{x}^{(i+1)} = \mathrm{prox}_{\alpha g}(\vect{x}^{(i)} - \alpha \nabla f)$ for a cost $f + g$ with a corner in $g$
- For $g = \lambda \Vert \vect{x} \Vert_1$ the shrinking is $\mathrm{sign}(x) \max(\vert x \vert - \alpha \lambda, 0)$, which sets small values to exactly zero
- Forgiving outliers (Huber): $\frac{1}{2} r^2$ for $\vert r \vert \le c$ and $c \vert r \vert - \frac{1}{2} c^2$ beyond it

**Under the hood.** A change of variable is one more link in the chain, so JAX carries it at no effort.
optax has the projections onto simple sets.
A corner has no derivative, which is why the corner gets its own step and JAX only sees the smooth part.

**Derivations.** jaxopt, which is no longer maintained but still explains these well: [constraints](https://jaxopt.github.io/stable/constrained.html), [corners](https://jaxopt.github.io/stable/non_smooth.html). vardax: [methane example](https://jejjohnson.github.io/vardax/methane-example/).

**Where it breaks.** Map the emissions without saying that they can't be negative, and 162 of 400 cells come out below zero.
Setting those to zero afterwards doubles the total, from 21 to 43, when the truth is 24.
Solving with the limit in place gives 25.5.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 6.1 ★ | Stay inside the walls: change the variable, or step and project back | adjective | `Reparametrisation` (structure) | glacier bed, emission map | log thickness, projections, what clipping does to a total | new, on `Reparametrisation`, optax's projections |
| 6.2 ⚒ | Rules that tie unknowns together: multipliers and quadratic programs | adjective | — | emission map | a known total, prices, limits that bind | new, needs code |
| 6.3 ⚒ | Corners in the cost: outliers, mostly-zero answers, proximal steps | adjective | — | earthquake, emission map | a bad clock, a few real sources, shrinking | new, needs code |
| 6.4 ⚒ | More than one valley: many starts | adjective | — | earthquake | basins, starts in a batch, how many are enough | new, needs code |

(opt-part-4)=
## Part IV · How sharp is it?

*How sure can you be?*

**What it is.**
You are at the bottom, and now the shape of the ground matters.
A sharp valley pins the answer down, and a flat one leaves it loose.
This part turns the shape into error bars, makes that affordable for large problems, and shows where the picture stops being true.
The second chapter does the same for data that are counts.

**The essence.** Steep sides mean a sure answer.

**Objectives.** By the end of the part you can:
- turn the curvature at a minimum into error bars;
- get the error bars you need without the whole matrix;
- say when they are wrong, and which way;
- fit a smooth field to counts.

(opt-ch7)=
### 7 · A Gaussian at the bottom

**Level 2 · noun phrase.** The answer with its certainty: a Gaussian at the bottom.

**ELI5.**
Drop a marble into a teacup and another onto a dinner plate.
Both come to rest at the lowest point.
Now knock the table.
The marble in the cup hardly moves, and the one on the plate rolls a long way.
If you had to say where the marble will be after the next knock, you would be sure about the cup and vague about the plate.

**What it is.**
The Laplace approximation fits a bowl to the bottom of the valley and reads the bowl as a Gaussian.
The first notebook does it for a methane retrieval and checks it against the exact answer.
The second is for problems where the covariance would not fit in memory, and gets variances, the best-known directions and random draws from products alone.
The third finds the limits, on an earthquake whose valley is not a bowl.

**The essence.** The curvature at the bottom is the inverse of the covariance.

**Objectives.** By the end of the chapter you can:
- report a retrieval with an error bar on every layer;
- get a variance, a draw or a leading direction without the covariance;
- spot a lopsided valley before you trust a symmetric error bar.

**Symbols.** $\vect{v}_k$ is a vector of random signs, $(D_x,)$, and $K$ is how many of them you draw.
$\vect{u}_k$ is a direction that the data pinned down, $(D_x,)$.
$\gvect{\xi}$ is random noise on the residuals, $(D_r,)$.
$g$ is a change of variable from $\vect{u}$, $(D_x,)$, to $\vect{x}$, with the Jacobian $\mat{J}_g$, $(D_x, D_x)$, and $\gmat{\Sigma}_u$ is the covariance of $\vect{u}$, $(D_x, D_x)$.

**Key equations**
- The bowl: $\mathcal{J}(\vect{x}) \approx \mathcal{J}(\hat{\vect{x}}) + \frac{1}{2} (\vect{x} - \hat{\vect{x}})^\top \gmat{\Lambda}_{x \mid y} (\vect{x} - \hat{\vect{x}})$
- The Gaussian in it: $p(\vect{x} \mid \vect{y}) \approx \mathcal{N}(\hat{\vect{x}}, \gmat{\Lambda}_{x \mid y}^{-1})$ with $\gmat{\Lambda}_{x \mid y} = \nabla^2 \mathcal{J}(\hat{\vect{x}}) \approx \mat{J}_r^\top \mat{J}_r$
- Variances from random signs: $\mathrm{diag}(\gmat{\Lambda}_{x \mid y}^{-1}) \approx \frac{1}{K} \sum_k \vect{v}_k \odot \gmat{\Lambda}_{x \mid y}^{-1} \vect{v}_k$, with every entry of $\vect{v}_k$ equal to $\pm 1$
- A few directions: $\gmat{\Sigma}_{x \mid y} \approx \gmat{\Sigma}_x - \sum_k \vect{u}_k \vect{u}_k^\top$, the prior less what the data took away
- A draw: shake the residuals and solve again, $\gvect{\delta} = \gmat{\Lambda}_{x \mid y}^{-1} \mat{J}_r^\top \gvect{\xi}$ with $\gvect{\xi} \sim \mathcal{N}(\vect{0}, \mat{I})$
- Through a change of variable: $\vect{x} = g(\vect{u})$ has covariance $\mat{J}_g \gmat{\Sigma}_u \mat{J}_g^\top$, to first order

**Under the hood.** `gauss_newton` keeps the precision as an operator made of one push and one pull.
Every result above is then a solve with that operator, so nothing of size $D_x \times D_x$ is stored.

**Derivations.** argminax: [quickstart](../guide/quickstart.md). vardax: [posterior covariance](https://jejjohnson.github.io/vardax/posterior-covariance/).

**Where it breaks.** Take a shallow earthquake, 6 km down, with every station at least 60 km away.
In one draw of the noise, the Gaussian at the bottom gives a 44% chance that it happened above the ground.
Its upper limit on the depth is 26 km, and the exact one is 14 km.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7.1 ★ | Curvature is certainty: the Laplace approximation | noun phrase | `Laplace` (model) | methane column | a bowl, error bars, checked on a grid | rework, [quickstart](../guide/quickstart.md), on `gauss_newton`, `Laplace` |
| 7.2 | Too big to invert: variances, leading directions, draws | verb | `marginal_variance` (primitive) | glacier bed | probes with error bars, low rank, shaking the residuals | new, on `marginal_variance`, `low_rank`, `sample_by_perturbation` |
| 7.3 ★ | When the valley isn't a bowl: what Laplace gets wrong | adjective | `push_forward` (primitive) | earthquake | lopsided depth, a better variable, against the exact answer | new, on `push_forward`, `sample` |

(opt-ch8)=
### 8 · Counts, not measurements

**Level 2 · noun.** Another cost, for data that are counts.

**ELI5.**
You count the cars that pass your window, minute by minute.
Most minutes there are none, some have one, and once there were five.
You would like a smooth curve that says how busy the road is.
Drawing a line through the counts doesn't work, because the zeros are not measurements of nothing.
A quiet road gives a zero most of the time, and so does a fairly busy one now and then.

**What it is.**
Counts are not a value plus noise, so the cost is no longer a sum of squares.
This chapter has one notebook, which puts a smooth field under the counts and runs Newton's method to its most probable shape.
It then shows the same answer as a loop: replace each count by a Gaussian stand-in, solve, and update the stand-ins until they settle.

**The essence.** Find a Gaussian stand-in for every count, and the problem is linear again.

**Objectives.** By the end of the chapter you can:
- write the cost of counts over a smooth field;
- run Newton's method to its lowest point, and read the error bars there;
- say what a Gaussian stand-in is, and why its precision changes from place to place.

**Symbols.** $y_i$ is the count in place $i$, and $z_i$ is the logarithm of the count you expect there, so $\vect{z}$ and $\vect{y}$ are both $(D_y,)$.
$\gvect{\mu}_z$ and $\gmat{\Lambda}_z$ are the prior mean, $(D_y,)$, and the prior precision, $(D_y, D_y)$, of that field.
$\hat{\vect{z}}$ is the field at the bottom, and $\gmat{\Lambda}_{z \mid y}$ is the precision there, $(D_y, D_y)$.

**Key equations**
- Counts: $y_i \sim \mathrm{Poisson}(e^{z_i})$, with a smooth field $\vect{z} \sim \mathcal{N}(\gvect{\mu}_z, \gmat{\Lambda}_z^{-1})$
- The cost: $\mathcal{J}(\vect{z}) = \sum_i (e^{z_i} - y_i z_i) + \frac{1}{2} (\vect{z} - \gvect{\mu}_z)^\top \gmat{\Lambda}_z (\vect{z} - \gvect{\mu}_z)$
- Its curvature: $\gmat{\Lambda}_{z \mid y} = \gmat{\Lambda}_z + \mathrm{diag}(e^{\hat{\vect{z}}})$, so busy places are better known
- A stand-in for each count: a value $\tilde{y}_i = z_i + (y_i - e^{z_i}) e^{-z_i}$ with precision $e^{z_i}$

**Under the hood.** The counts add only a diagonal to the curvature.
`laplace_mode` therefore solves with the structure of the smooth field, and gaussx supplies the solve.

**Derivations.** Still to be written. The same step inside a Gaussian process is in [chapter 11 of the Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/).

**Where it breaks.** Take logs of the counts and fit a smooth curve by least squares, and the fitted curve adds up to 216 strikes when 160 were counted.
With the right cost for counts it adds up to 160.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 | A smooth field under counts: Newton to the mode, and Gaussian sites | noun phrase | `laplace_mode` (algorithm) | lightning | zeros that carry information, damped Newton, stand-ins that settle | new, on `laplace_mode`, `laplace_mode_sites`, `site_fixed_point` |

(opt-part-5)=
## Part V · What did the data tell you?

*And what did you already believe?*

**What it is.**
An answer with an error bar can still be mostly your own opinion handed back to you.
This part separates the two.
It has one chapter, and it is the one to read before you publish a retrieval.

**The essence.** Ask how the answer would change if the truth did.

**Objectives.** By the end of the part you can:
- say how many numbers the data really gave you;
- compare two priors by what the data think of them.

(opt-ch9)=
### 9 · Data or prior?

**Level 2 · verb.** Ask what the data told you, and what the prior did.

**ELI5.**
You see someone through frosted glass and say "that's my brother".
You are right, but how much of that came from the glass?
You could make out a tall shape in a blue coat, and you filled in the rest because you were expecting him.
If a stranger of the same height had walked past in a blue coat, you would have said the same thing.
To find out what the glass tells you, ask what would have made you change your mind.

**What it is.**
The averaging kernel says how the answer moves when the truth moves, layer by layer.
Its trace counts how many independent numbers the data supplied.
The first notebook builds both for a methane column.
The second measures the same thing in units of information, and then asks the data how strong the prior should have been.

**The essence.** What the data didn't move came from you.

**Objectives.** By the end of the chapter you can:
- read a row of an averaging kernel as a blur;
- count the degrees of freedom of a retrieval, exactly or from random probes;
- choose the width of a prior by its evidence.

**Symbols.** $\mat{A}$ is the averaging kernel, $(D_x, D_x)$, and $d_s$ and $\mathcal{I}$ are numbers.
$\vect{x}$ here is the truth, and $\vert \cdot \vert$ is the determinant of a matrix.
$p(\vect{y})$ is the probability of the data under the whole model, with the unknowns averaged out.

**Key equations**
- The averaging kernel: $\mat{A} = \partial \hat{\vect{x}} / \partial \vect{x} = \mat{I} - \gmat{\Sigma}_{x \mid y} \gmat{\Sigma}_x^{-1}$
- What you report: $\hat{\vect{x}} \approx \gvect{\mu}_x + \mat{A} (\vect{x} - \gvect{\mu}_x)$, plus noise
- Degrees of freedom: $d_s = \mathrm{tr} \mat{A}$, between zero and the number of data
- Information: $\mathcal{I} = \frac{1}{2} \log (\vert \gmat{\Sigma}_x \vert / \vert \gmat{\Sigma}_{x \mid y} \vert)$, in nats
- Evidence: $\log p(\vect{y}) \approx \log p(\vect{y}, \hat{\vect{x}}) + \frac{D_x}{2} \log 2 \pi - \frac{1}{2} \log \vert \gmat{\Lambda}_{x \mid y} \vert$

**Under the hood.** Everything here is a trace or a determinant of the operator from chapter 7.
For small problems `averaging_kernel` builds the matrix.
For large ones `degrees_of_freedom` uses random probes and returns a standard error with the count.

**Derivations.** argminax: [quickstart](../guide/quickstart.md). vardax: [methane example](https://jejjohnson.github.io/vardax/methane-example/).

**Where it breaks.** Put 40% more methane in the lowest of ten layers, and the retrieval puts 10% there and spreads the rest over the layers above.
The data supplied 2.3 numbers, not ten.
The average over the column is right to a tenth of a percent.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 9.1 ★ | Averaging kernels and degrees of freedom | verb | `averaging_kernel` (primitive) | methane column | rows as blurs, counting what the data gave, a whole swath with probes | rework, [quickstart](../guide/quickstart.md), on `averaging_kernel`, `degrees_of_freedom` |
| 9.2 | Information, evidence, and how strong the prior should be | verb | `information_content` (primitive) | methane column | nats, a prior too tight and too loose, comparing models | new, on `information_content`, `evidence`, `optimize_prior_precision` |

(opt-part-6)=
## Part VI · How does the bottom move?

*What if the problem changes a little?*

**What it is.**
Change one measurement, or make the prior a little wider, and the bottom of the valley moves.
This part works out how far, without solving again.
Once a minimum has a derivative it can sit inside something larger, such as another cost, a network or a sampler.
The second chapter puts one minimum inside another, which is bilevel optimisation.

**The essence.** An answer is a function of the question, and functions have derivatives.

**Objectives.** By the end of the part you can:
- differentiate an answer with respect to anything that went in;
- pick a way to do it when the solver stops early;
- tune one problem with the answer of another.

(opt-ch10)=
### 10 · Differentiate the answer

**Level 2 · verb.** Differentiate the answer.

**ELI5.**
You have spent ten minutes getting the shower to the right temperature.
Then somebody turns the boiler up one notch.
You don't start from scratch.
You know how the tap behaves around this point, so you know roughly how far to turn it back.
It doesn't matter how you found the right setting in the first place, with three careful moves or thirty clumsy ones.

**What it is.**
The first notebook uses the one thing that is true at any minimum, that the slope is zero, and gets the derivative of the answer from it with a single linear solve.
It writes that out by hand as a `custom_jvp`, and then does it in one line.
The second compares four ways of getting a derivative through a loop: keep every step, keep some and recompute the rest, keep only the last few, or use the rule from the first notebook.

**The essence.** The derivative of an answer depends on where you stopped, and not on how you got there.

**Objectives.** By the end of the chapter you can:
- derive the rule from the slope being zero, and apply it to a root, a fixed point or a limit;
- get the gain of a retrieval from one solve per direction;
- choose between the four ways by memory, by cost and by how well the solver converged;
- refuse a gradient from a solve that failed.

**Symbols.** $F(\vect{x}, \gvect{\theta})$ is any condition that holds at the answer, and returns $D_x$ numbers.
$\nabla^2_{\vect{x} \gvect{\theta}} \mathcal{J}$ is the slope's own slope in $\gvect{\theta}$, $(D_x, D_\theta)$.
$\ell(\hat{\vect{x}})$ is a loss, one number, and $\vect{w}$ is the adjoint, $(D_x,)$.
$\mat{G}$ is the gain, $(D_x, D_y)$, and $\rho$, between 0 and 1, is the factor by which each round of a loop shrinks the error.

**Key equations**
- What holds at the bottom: $\nabla_{\vect{x}} \mathcal{J}(\hat{\vect{x}}(\gvect{\theta}); \gvect{\theta}) = \vect{0}$, for every $\gvect{\theta}$
- Differentiate it: $\partial \hat{\vect{x}} / \partial \gvect{\theta} = -(\nabla^2_{\vect{x} \vect{x}} \mathcal{J})^{-1} \nabla^2_{\vect{x} \gvect{\theta}} \mathcal{J}$
- For any condition $F(\hat{\vect{x}}, \gvect{\theta}) = \vect{0}$: $\partial \hat{\vect{x}} / \partial \gvect{\theta} = -(\partial_{\vect{x}} F)^{-1} \partial_{\gvect{\theta}} F$
- Pulled back from a loss $\ell(\hat{\vect{x}})$: solve $(\partial_{\vect{x}} F)^\top \vect{w} = \nabla \ell$ once, and then $\nabla_{\gvect{\theta}} \ell = -(\partial_{\gvect{\theta}} F)^\top \vect{w}$
- The gain of a retrieval: $\mat{G} = \partial \hat{\vect{x}} / \partial \vect{y}$, and $\mat{G} \mat{H}$ is the averaging kernel of [chapter 9](#opt-ch9)
- Keeping the last $k$ steps of a loop that shrinks errors by $\rho$: a relative error of order $\rho^k$

**Under the hood.** Keeping every step is JAX pulling back through the loop, and the memory grows with the number of steps.
optimistix replaces that by one solve (`ImplicitAdjoint`) or by checkpoints (`RecursiveCheckpointAdjoint`).
argminax adds the last $k$ steps (`KStep`, `OneStep`), and a version of the solve that never raises (`safe_implicit_adjoint`).

**Derivations.** argminax: [quickstart](../guide/quickstart.md). vardax: [adjoint methods](https://jejjohnson.github.io/vardax/adjoint-methods/). jaxopt: [implicit differentiation](https://jaxopt.github.io/stable/implicit_diff.html).

**Where it breaks.** Stop the earthquake solver after four steps, with `throw=False`, and the depth is 7 km off.
The gradient comes back as usual and is 54% off, with nothing to warn you.
Keeping all four steps gives 44%, so that doesn't help either.
After twelve steps both are right.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 10.1 ★ | One more solve: the implicit function theorem, for any solver with an optimality condition | adverb | `optimistix.ImplicitAdjoint` (strategy) | methane column | zero slope, by hand with `custom_jvp`, the gain | rework, [quickstart](../guide/quickstart.md), on optimistix's `ImplicitAdjoint` |
| 10.2 ★ | Four ways back through a loop: unroll, checkpoint, last few steps, implicit | adverb | `KStep` (strategy) | glacier bed | memory against steps, stopped early, one table to choose from | new, on `KStep`, `OneStep`, `to_optimistix_adjoint` |

(opt-ch11)=
### 11 · A valley inside a valley

**Level 2 · verb.** Tune the question, by data the inner problem never saw.

**ELI5.**
A coach sets the training plan, and the runner does the best she can with it.
The coach can't run the race.
All he can do is change the plan, watch how she does on a practice race she hasn't trained for, and adjust.
So there are two goals and two people, and one of them acts only through the other.
The question for the coach is how the result would change if he changed the plan a little.

**What it is.**
A bilevel problem has an inner cost that finds an answer and an outer cost that judges it.
The outer unknowns are the settings of the inner problem, such as the strength of a prior or the weight on a kind of data.
The first notebook states the problem, derives its gradient and sets the strength of a prior with data that were held back.
The second asks what happens when the inner problem is never quite solved, which is the usual case.
The third shares one outer problem among many inner ones, so that all the pixels of a scene teach each other their prior.

**The essence.** Change the question, and judge the answer by something the inner problem never saw.

**Objectives.** By the end of the chapter you can:
- recognise a bilevel problem, and say who chooses what;
- get the outer gradient from one extra solve;
- tell a cheap outer gradient from a correct one;
- learn one prior from many small problems.

**Symbols.** $\mathcal{J}(\vect{x}; \gvect{\theta})$ is the inner cost and $L$ is the outer loss, a number each.
$\nabla^2_{\vect{x} \vect{x}} \mathcal{J}$ is the inner Hessian, $(D_x, D_x)$, and $\nabla^2_{\vect{x} \gvect{\theta}} \mathcal{J}$ is the mixed one of [chapter 10](#opt-ch10), $(D_x, D_\theta)$.
$k$ is the number of inner steps that are kept, and $p$ counts the pixels.

**Key equations**
- The inner problem: $\hat{\vect{x}}(\gvect{\theta}) = \mathrm{argmin}_{\vect{x}} \mathcal{J}(\vect{x}; \gvect{\theta})$
- The outer problem: $\hat{\gvect{\theta}} = \mathrm{argmin}_{\gvect{\theta}} L(\hat{\vect{x}}(\gvect{\theta}), \gvect{\theta})$, with $L$ measured on data that were held back
- The outer gradient: $\frac{\mathrm{d} L}{\mathrm{d} \gvect{\theta}} = \partial_{\gvect{\theta}} L - (\nabla^2_{\vect{x} \gvect{\theta}} \mathcal{J})^\top (\nabla^2_{\vect{x} \vect{x}} \mathcal{J})^{-1} \partial_{\vect{x}} L$
- The last step only: replace $(\nabla^2_{\vect{x} \vect{x}} \mathcal{J})^{-1}$ by $\alpha \mat{I}$, for an inner step of length $\alpha$
- The last $k$ steps: replace it by $\alpha \sum_{j < k} (\mat{I} - \alpha \nabla^2_{\vect{x} \vect{x}} \mathcal{J})^j$, which tends to the inverse
- Many inner problems: $\hat{\gvect{\theta}} = \mathrm{argmin}_{\gvect{\theta}} \sum_p L_p(\hat{\vect{x}}_p(\gvect{\theta}))$, one term for each pixel $p$

**Under the hood.** `hypergradient` solves the inner problem, then asks JAX for the gradient of the outer one.
The chosen adjoint carries that gradient through the inner solve.
With the implicit one it costs one linear solve, however many settings there are.

**Derivations.** argminax: the docstring of [`hypergradient`](xref:api#argminax.adjoint.hypergradient). vardax: [adjoint methods](https://jejjohnson.github.io/vardax/adjoint-methods/), and the [data assimilation series](https://jejjohnson.github.io/vardax/notebooks/tutorials/), where 19.1 learns the weights of a 4DVar cost.

**Where it breaks.** On a smooth profile with 40 unknowns, the true outer gradient is 1.39 and the implicit one agrees with it.
Keeping the last ten inner steps gives 0.92, and keeping only the last gives 0.14.
Both stay wrong even after the inner problem has converged completely.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 11.1 ★ | Two costs, two sets of unknowns: let held-out data set the prior | verb | `hypergradient` (primitive) | glacier bed | inner and outer, the outer gradient, against the evidence of 9.2 | new, on `hypergradient` |
| 11.2 | When the inner solve isn't finished: warm starts, cheap gradients, and samplers | adverb | `safe_implicit_adjoint` (setup) | glacier bed | the last few steps, one step each in turn, a failed solve inside a sampler | new, on `KStep`, `OneStep`, `safe_implicit_adjoint` |
| 11.3 | Many inner problems, one outer: learn a prior shared by every pixel | noun | `hypergradient` (primitive) | methane column | a scene as a training set, batched inner solves, a pixel it never saw | new, on `hypergradient` |

(opt-part-7)=
## Part VII · Never reaching the bottom

*What if you train instead of solve?*

**What it is.**
With thousands of samples and a model that has to learn from them, you never compute the whole cost.
You look at a handful of samples, take a step and look at the next handful.
The slope is noisy, the solver never settles, and other habits take over.
This part is about optax, which builds optimisers for that world out of small parts with a memory.
It ends with optimisers whose memory is a Gaussian over the answer.

**The essence.** When the slope is noisy, what you remember matters more than where you are.

**Objectives.** By the end of the part you can:
- say what a small batch does to the last stage of training;
- read, build and extend an optax optimiser;
- train with error bars, and check them.

(opt-ch12)=
### 12 · Noisy slopes

**Level 2 · adverb.** From noisy slopes, a handful of data at a time.

**ELI5.**
You are making soup for a hundred people and want to get the salt right.
You taste one spoonful, add a pinch, stir and taste again.
Each spoonful is a little different, so some pinches are wrong.
Early on it doesn't matter, because the soup is far too bland and any pinch helps.
Near the end you keep overshooting, unless you make the pinches smaller.

**What it is.**
This chapter has one notebook.
It trains a scheme for the mixing of the ocean on a few samples at a time, and shows the two stages that every such run has.
First the noise doesn't matter and progress is fast.
Then the noise is all that is left, and the cost hovers above its lowest value for as long as the steps stay the same size.

**The essence.** Small batches are fast at first and noisy forever, until you shrink the steps.

**Objectives.** By the end of the chapter you can:
- say how the noise in the slope depends on the size of the batch;
- recognise the floor, and lower it;
- know when to stop training and solve the whole problem.

**Symbols.** $\ell_n(\gvect{\theta})$ is the cost of sample $n$ out of $N$, a number, and $\mathcal{B}$ is a random batch of $B$ samples.
$\vect{g}$ is the gradient from the batch, $(D_\theta,)$, and $\gmat{\Sigma}_g$ is the covariance of the gradients of single samples, $(D_\theta, D_\theta)$.

**Key equations**
- A batch of $B$ from $N$ samples: $\vect{g} = \frac{1}{B} \sum_{n \in \mathcal{B}} \nabla \ell_n(\gvect{\theta})$, which is right on average
- Its noise: $\mathrm{Cov}[\vect{g}] \approx \gmat{\Sigma}_g / B$, for a covariance $\gmat{\Sigma}_g$ between samples
- Plain descent on noisy slopes: $\gvect{\theta}^{(i+1)} = \gvect{\theta}^{(i)} - \alpha \vect{g}$
- The floor: the cost hovers above its lowest value by an amount that grows like $\alpha / B$

**Under the hood.** One pull per step, over the batch and not over all the data.
Nothing else changes for JAX.

**Derivations.** argminax: [the Bayesian learning rule](../math/bayesian_learning_rule.md), for the gradient of a batch.

**Where it breaks.** With batches of eight and steps of a fixed size, Adam ends up hovering 0.014 above the lowest cost.
Let the steps shrink to zero over the same 5000 steps, and it ends ninety times closer.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 12.1 ★ | A handful of data at a time: why the slope is noisy, and what that changes | adverb | — | ocean mixing | two stages, the floor, batch size against step size | new |

(opt-ch13)=
### 13 · Optax: small parts that snap together

**Level 2 · adverb.** With an optimiser built from small parts.

**ELI5.**
A guitarist has a row of pedals on the floor.
Each one does a single thing to the sound: one makes it louder, one makes it crunchy, one adds an echo.
The signal goes in at one end and comes out at the other.
Swap the crunch and the echo and you get a different sound, even though the pedals are the same.
Some pedals also remember: the echo is nothing but a memory of what you played a moment ago.

**What it is.**
An optimiser in optax is a pair of functions, one that sets up a memory and one that turns a slope into a step.
The first notebook looks inside that memory, for one optimiser after another, and shows what happens when you lose it.
The second builds Adam from its parts and then changes their order.
The next three are the tools of daily work: settings that change during a run, different rules for different parameters, and protection against bad steps.
The last writes a new part from scratch, one that uses curvature.

**The essence.** An optimiser is a chain of small parts, and its state is what the parts remember.

**Objectives.** By the end of the chapter you can:
- print the state of an optimiser, and say what every number in it is for;
- save and restore a run without losing its memory;
- build Adam, and predict what a change of order does;
- give each group of parameters its own rule, or none;
- write your own part, and put it in a chain.

**Symbols.** $\vect{g}$ is the gradient, $(D_\theta,)$, and $\Delta \gvect{\theta}$ is the change it leads to, $(D_\theta,)$.
$\vect{m}$ stands for the memory of an optimiser, and for momentum and Adam it is a running sum or average of the gradient, $(D_\theta,)$.
$\vect{c}$ is the running average of its square, $(D_\theta,)$, and $\beta$, $\beta_1$ and $\beta_2$, between 0 and 1, say how long the memory is.
$\epsilon$ is a small number that stops a division by zero, and $c$ is the longest gradient that clipping lets through.
$u_1$, $u_2$ and $u_3$ are the parts of a chain, each from $D_\theta$ numbers to $D_\theta$ numbers, and $\mat{P}$ is $(D_\theta, D_\theta)$.

**Key equations**
- Two functions: $\vect{m} = \mathrm{init}(\gvect{\theta})$ and $(\Delta \gvect{\theta}, \vect{m}) \leftarrow \mathrm{update}(\vect{g}, \vect{m}, \gvect{\theta})$, then $\gvect{\theta} \leftarrow \gvect{\theta} + \Delta \gvect{\theta}$
- Momentum: $\vect{m} \leftarrow \beta \vect{m} + \vect{g}$ and $\Delta \gvect{\theta} = -\alpha \vect{m}$
- Adam: $\vect{m} \leftarrow \beta_1 \vect{m} + (1 - \beta_1) \vect{g}$, $\vect{c} \leftarrow \beta_2 \vect{c} + (1 - \beta_2) \vect{g} \odot \vect{g}$ and $\Delta \gvect{\theta} = -\alpha \hat{\vect{m}} / (\sqrt{\hat{\vect{c}}} + \epsilon)$, where the hats correct for a start from zero
- A chain: $\Delta \gvect{\theta} = (u_3 \circ u_2 \circ u_1)(\vect{g})$, and in general $u_2 \circ u_1 \ne u_1 \circ u_2$
- Clipping: $\vect{g} \leftarrow \vect{g} \min(1, c / \Vert \vect{g} \Vert)$
- A natural gradient: $\Delta \gvect{\theta} = -\alpha \mat{P}^{-1} \vect{g}$, for an operator $\mat{P}$ that holds curvature

For 50 unknowns, the memories compare like this.

| Optimiser | What it remembers | Numbers kept |
| --- | --- | --- |
| Gradient descent | nothing | 0 |
| Momentum | a velocity | 50 |
| Adam | two running averages and a counter | 101 |
| L-BFGS (optax) | its last ten steps, and its line search | 1166 |
| BFGS (optimistix) | its guess of the curvature, and the current point | 2657 |
| `blr_full_rank` | a whole Gaussian | 2551 |

**Under the hood.** optax never differentiates anything.
JAX hands it a slope, and it hands back a step, which is why any part fits any model.
The state is a plain tree of arrays, so it can be saved, batched and compiled like everything else.

**Derivations.** optax: [documentation](https://optax.readthedocs.io/en/latest/). The training loop, checkpoints and data loading are in [pipekit](https://jejjohnson.github.io/pipekit/).

**Where it breaks.** Train a bowl with 50 unknowns until the loss is 0.00000003, then clear Adam's memory and leave the weights where they are.
The loss jumps to 5.5.
That is what a restart does when only the weights were saved.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 13.1 ★ | Two functions and a memory: init, update, and what is in the state | noun | — | ocean mixing | reading a state, the table above, stop and carry on | new |
| 13.2 ★ | Build Adam from parts: chains, and why the order matters | adverb | `optax.chain` (setup) | ocean mixing | `chain`, weight decay before and after the scaling | new |
| 13.3 | Settings that move: schedules, warm-up, and changing them mid-run | adverb | `optax.inject_hyperparams` (setup) | ocean mixing | schedules, `inject_hyperparams`, reading a setting from the state | new |
| 13.4 | Different rules for different parameters: groups, masks, freezing | adverb | `optax.partition` (setup) | ocean mixing | `partition`, `masked`, physics and network side by side | new |
| 13.5 | Guard rails: clipping, bad steps, adding up small batches, averaged weights | adverb | `optax.clip_by_global_norm` (strategy) | ocean mixing | `clip_by_global_norm`, `apply_if_finite`, `MultiSteps`, `ema` | new |
| 13.6 ★ | Write your own part: preconditioning and natural gradients as a transform | adverb | `scale_by_preconditioner` (strategy) | ocean mixing | an operator in the chain, extra arguments, against Adam | new, on `scale_by_preconditioner`, `preconditioned_sgd` |

(opt-ch14)=
### 14 · A Gaussian in the memory

**Level 2 · noun phrase.** The answer held in the optimiser's memory.

**ELI5.**
Two cooks have tasted the same soup all afternoon.
One of them remembers only the recipe he ended up with.
The other also remembers how much the taste changed every time she touched the salt, the pepper or the stock.
Ask both of them how sure they are about the salt.
Only the second one can tell you, and she worked it out while she was cooking.

**What it is.**
The optimisers in `argminax.blr` keep a Gaussian over the parameters as their state, and move it a little with every batch.
The first notebook runs one update in four sizes, from a full matrix down to one number per weight, and reads the Gaussian out at the end.
The second puts the two halves of the series side by side: the same problem solved to the bottom and then measured, and trained with a Gaussian in the memory.

**The essence.** Let the optimiser's memory be the posterior.

**Objectives.** By the end of the chapter you can:
- derive the update, and see weight decay, Adam and Newton's method inside it;
- pick a size for the Gaussian, from full to diagonal;
- check the error bars against a solve;
- say when to solve and when to train.

**Symbols.** In this chapter $\mathcal{J}(\gvect{\theta})$ is the cost of the data alone, because the prior has terms of its own and must not count twice.
$q$ is the Gaussian in the memory, with the mean $\gvect{\mu}_\theta$, $(D_\theta,)$, and the precision $\gmat{\Lambda}_\theta$, $(D_\theta, D_\theta)$.
$p(\gvect{\theta})$ is the prior, with the mean $\gvect{\mu}_0$, $(D_\theta,)$, and the precision $\delta$, which is one number here and not a step.
$\mathrm{KL}$ measures how far one distribution is from another.
$\vect{g}$ is the gradient of that cost, $(D_\theta,)$, and $\mat{C}$ is an estimate of its curvature, $(D_\theta, D_\theta)$.

**Key equations**
- What is minimised: $\mathcal{L}(q) = \mathbb{E}_q[\mathcal{J}(\gvect{\theta})] + \mathrm{KL}[q(\gvect{\theta}) \Vert p(\gvect{\theta})]$, over Gaussians $q = \mathcal{N}(\gvect{\mu}_\theta, \gmat{\Lambda}_\theta^{-1})$
- The memory of sharpness: $\gmat{\Lambda}_\theta \leftarrow (1 - \alpha) \gmat{\Lambda}_\theta + \alpha (\delta \mat{I} + \mat{C})$, for a prior precision $\delta$ and an estimate $\mat{C}$ of the curvature
- The step: $\gvect{\mu}_\theta \leftarrow \gvect{\mu}_\theta - \alpha \gmat{\Lambda}_\theta^{-1} (\vect{g} + \delta (\gvect{\mu}_\theta - \gvect{\mu}_0))$
- Where it settles: $\gmat{\Lambda}_\theta = \delta \mat{I} + \nabla^2 \mathcal{J}(\gvect{\mu}_\theta)$ with the exact curvature, the Gaussian of [chapter 7](#opt-ch7)
- The cheap curvature: $\mat{C} = \vect{g} \vect{g}^\top$, which depends on the batch

**Under the hood.** Each rule is an optax part, so it fits in a chain.
`blr_posterior` reads its state as the same `Laplace` object that chapter 7 returns, and the diagnostics of chapter 9 work on it.

**Derivations.** argminax: [the Bayesian learning rule](../math/bayesian_learning_rule.md), [its guide](../guide/blr.md).

**Where it breaks.** Train the mixing scheme on 2000 samples with the default curvature, and the error bars depend on the batch.
With batches of eight they are sixteen times too narrow, and with all the data at once they are three to eight times too wide.
With the Gauss–Newton curvature and batches of 128 they are right to about 3%.
The fix is planned in [argminax#133](https://github.com/jejjohnson/argminax/issues/133).

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 14.1 ★ | The Bayesian learning rule: full, low-rank, diagonal, and IVON for a network | noun phrase | `blr_full_rank` (strategy) | ocean mixing | one update in four sizes, the curvature you feed it, reading the Gaussian | rework, [the walkthrough](blr_walkthrough.ipynb), on `blr_full_rank`, `blr_low_rank`, `blr_diagonal`, `ivon` |
| 14.2 | Solved or trained? One problem, both ways | adverb | `blr_posterior` (primitive) | ocean mixing | the same budget, the same error bars, when each one wins | new, on `blr_posterior`, `gauss_newton` |

(opt-part-8)=
## Part VIII · No slope

*What if you can only run the model and look?*

**What it is.**
Some models give you a number and nothing else.
They are old, or they belong to somebody else, or one run takes a week.
This part is about what to do then, and about how much you pay for not having a slope.

**The essence.** Without a slope every run is a question, so ask good ones.

**Objectives.** By the end of the part you can:
- search without gradients, and say why it stops working as the unknowns pile up;
- spend a dozen runs where they tell you most.

(opt-ch15)=
### 15 · Ask, then choose

**Level 2 · adverb.** Without a slope, by well-chosen runs.

**ELI5.**
You have money to dig twelve wells, and you want the one with the sweetest water.
You could dig them in a neat grid and hope.
Or you could dig three, taste them, and draw a rough map of where the water seems to get better and where you simply don't know.
The fourth well goes where it might be good, or where you know the least.
Every well improves the map, and the map picks the next well.

**What it is.**
The first notebook searches with nothing but values of the cost: shrinking triangles, small differences, and steps smoothed with noise.
It counts the runs, and compares the bill with a solver that has a gradient.
The second fits a cheap model to the few runs you have, with error bars, and lets those choose the next run.

**The essence.** Model what you don't know, and look there.

**Objectives.** By the end of the chapter you can:
- estimate a slope from values alone, and count what it costs;
- choose the next run from a prediction and its error bar;
- tell whether twelve runs were enough.

**Symbols.** $\gvect{\epsilon}$ is a random push, $(D_\theta,)$, and $\sigma$ is its size.
In the model of the cost, $\mu(\gvect{\theta})$ and $\sigma(\gvect{\theta})$ are its guess at the cost and the error bar on that guess, one number each.
$a(\gvect{\theta})$ is how much you expect to gain from a run at $\gvect{\theta}$, and $\phi$ and $\Phi$ are the density and the cumulative probability of a standard Gaussian.

**Key equations**
- A slope from values: $D_\theta + 1$ runs with small steps, against a few runs' worth of work for one pull
- A slope from noise: $\nabla \mathbb{E}[\mathcal{J}(\gvect{\theta} + \sigma \gvect{\epsilon})] = \frac{1}{\sigma} \mathbb{E}[\mathcal{J}(\gvect{\theta} + \sigma \gvect{\epsilon}) \gvect{\epsilon}]$ with $\gvect{\epsilon} \sim \mathcal{N}(\vect{0}, \mat{I})$, which works even where $\mathcal{J}$ has steps
- A cheap model of the cost: $\mathcal{J}(\gvect{\theta}) \sim \mathcal{N}(\mu(\gvect{\theta}), \sigma^2(\gvect{\theta}))$ given the runs so far
- Expected improvement on the best run $\mathcal{J}^\star$: $a(\gvect{\theta}) = \mathbb{E}[\max(\mathcal{J}^\star - \mathcal{J}(\gvect{\theta}), 0)] = (\mathcal{J}^\star - \mu) \Phi(z) + \sigma \phi(z)$ with $z = (\mathcal{J}^\star - \mu) / \sigma$
- The next run: $\gvect{\theta}_\text{next} = \mathrm{argmax}_{\gvect{\theta}} a(\gvect{\theta})$

**Under the hood.** The expensive model is never differentiated.
The cheap one is, so `BayesOpt` finds the next run with an ordinary optimistix minimiser from several starts.

**Derivations.** argminax: [Bayesian optimisation](../guide/bayesopt.md). The cheap model itself is a subject of the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/).

**Where it breaks.** Tune two mixing rates in a water column with twelve runs.
Over ten repeats, blind guessing found a better setting than Bayesian optimisation in three.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 15.1 | Search without gradients, or smooth the steps with noise | adverb | `optimistix.NelderMead` (strategy) | earthquake | Nelder–Mead, small differences, smoothing, counting runs | new, on optimistix's `NelderMead` |
| 15.2 ★ | Twelve runs and no more: Bayesian optimisation | adverb | `BayesOpt` (model) | ocean mixing | a model of the cost, where to look next, against blind guessing | rework, [the guide](../guide/bayesopt.md), on `BayesOpt`, `expected_improvement` |

(opt-part-9)=
## Part IX · Put it to work

*Does it hold up on a real problem?*

**What it is.**
Three larger problems, one notebook each.
Each is chosen because it needs most of the series at once, and each one ends with a check that could fail.

**The essence.** The method is finished when the check passes.

**Objectives.** By the end of the part you can:
- plan a whole study, from the cost to the check;
- say which choice in it mattered most.

(opt-ch16)=
### 16 · Atmosphere

**Level 1 · sentence.** Methane over a whole swath, one small valley per pixel.

**ELI5.**
A satellite takes a strip of pictures over a gas field, with thousands of tiny squares in it.
In every square you want to know how much methane there is.
Doing them one by one would take all night, and a few of them are over clouds or water and make no sense.
You want the whole strip in a minute, with an honest error bar on each square and a mark on the ones that failed.

**What it is.**
The chapter retrieves methane for every pixel of a swath in one batch.
Each pixel gets an answer, an error bar, a count of what the data gave and a word on whether the solve worked.
The error bars are then tested: over many made-up scenes, the truth should fall inside them as often as they claim.

**The essence.** Thousands of small valleys, and one honest report on each.

**Objectives.** By the end of the chapter you can:
- run a retrieval over a swath without one bad pixel stopping it;
- test whether an error bar means what it says.

**Symbols.** $p$ counts the pixels, and $\vect{y}_p$ and $\hat{\vect{x}}_p$ are the data, $(D_y,)$, and the answer, $(D_x,)$, of one of them.

**Key equations**
- One cost per pixel: $\hat{\vect{x}}_p = \mathrm{argmin}_{\vect{x}} \mathcal{J}(\vect{x}; \vect{y}_p)$, with the prior shared
- The check: a 90% interval should hold the truth in 90% of the pixels

**Under the hood.** `vmap` turns one solver into thousands, and the batch runs until its slowest pixel is done.

**Derivations.** vardax: [methane example](https://jejjohnson.github.io/vardax/methane-example/).

**Where it breaks.** Still to be measured.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 16.1 | Methane over a whole swath, with error bars you can check | sentence | — | methane column | a batch of solves, failed pixels, coverage | new |

(opt-ch17)=
### 17 · Ice

**Level 1 · sentence.** The bed under a glacier, from its surface.

**ELI5.**
You want to know how thick a glacier is, and you can't drill through it.
You can see how fast its surface moves.
Thick ice flows much faster than thin ice on the same slope, so the speed gives the thickness away.
The trouble is that the bed may be slippery in places, and slippery ice is fast too.
So you have one measurement and two possible reasons for it.

**What it is.**
The chapter maps the bed under a glacier from the speed at its surface and a few places where radar has measured the depth.
The thickness stays positive, and smoothness is part of the cost.
The strength of the prior comes from data that were held back, and the error bars from the curvature at the bottom.

**The essence.** The surface remembers the bed, but only its broad shape.

**Objectives.** By the end of the chapter you can:
- invert a flow model for a field of unknowns;
- show which features of the bed the surface can see, and which it can't.

**Symbols.** Three fields run along the glacier, with one value at each of $D_x$ points $s$: the speed of the surface $u$, the thickness of the ice $H$, and the height of the surface, which is $h$ here.
$A$ says how soft the ice is, $n$ is a fixed power, $\rho$ is the density of ice, and $g$ is gravity.
$H_0$ is a typical thickness, and $\vect{z}$ is the unknown, $(D_x,)$, with the prior covariance $\gmat{\Sigma}_z$, $(D_x, D_x)$.
$\vect{y}$ holds the measured speeds and $\sigma$ is their noise.

**Key equations**
- Speed from thickness: $u = \frac{2 A}{n + 1} (\rho g \vert \partial_s h \vert)^n H^{n+1}$ with $n = 3$
- Keep it positive: $H = H_0 e^z$, with a smooth $z$
- The cost: $\mathcal{J}(\vect{z}) = \frac{1}{2} \Vert (u(\vect{z}) - \vect{y}) / \sigma \Vert^2 + \frac{1}{2} \vect{z}^\top \gmat{\Sigma}_z^{-1} \vect{z}$

**Under the hood.** Gauss–Newton with conjugate gradients, and one more solve for the held-out data.

**Derivations.** Still to be written.

**Where it breaks.** Still to be measured.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 17.1 | The bed under a glacier, from its surface | sentence | — | glacier bed | an inverse problem from start to finish, what the surface can't see | new |

(opt-ch18)=
### 18 · Ocean

**Level 1 · sentence.** A mixing scheme tuned three ways, on one budget.

**ELI5.**
The sun warms the top of the sea, and wind and waves stir that warmth down.
A computer model of the ocean can't see the stirring, because it happens in swirls smaller than its grid.
So it uses a rule of thumb with a few knobs.
You have some measurements and enough computer time for a fixed number of runs, and you have to decide how to set the knobs.

**What it is.**
The chapter sets the knobs of a mixing scheme three times with the same budget of runs.
The first way solves for them, the second trains on small batches, and the third treats the model as a black box.
Then it compares the answers, their error bars and what each one needed from you.

**The essence.** The right tool depends on what the model will tell you.

**Objectives.** By the end of the chapter you can:
- compare methods on equal terms;
- explain to a colleague which one to use, and why.

**Symbols.** $T$ is the temperature of the water at depth $s$ and time $t$, and $\kappa$ is how fast heat mixes there.
$\gvect{\theta} = (\theta_0, \theta_1, \theta_2)$ holds the three numbers of the scheme.

**Key equations**
- A column of water: $\partial_t T = \partial_s (\kappa \partial_s T)$, with a mixing rate $\kappa$
- The scheme: $\kappa(\mathrm{Ri}; \gvect{\theta}) = \theta_0 / (1 + \theta_1 \mathrm{Ri})^2 + \theta_2$, where the Richardson number $\mathrm{Ri}$ says how stable the water is

**Under the hood.** The same model three times: with a push and a pull, with a pull on a batch, and with neither.

**Derivations.** argminax: [the Bayesian learning rule](../math/bayesian_learning_rule.md), [Bayesian optimisation](../guide/bayesopt.md).

**Where it breaks.** Still to be measured.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 18.1 | Tuning a mixing scheme: three ways to spend the same budget | sentence | — | ocean mixing | solve, train or ask, one table at the end | new |

(opt-left-out)=
## What this page leaves out

These subjects touch optimisation and are taught elsewhere, or not at all, on purpose.

- **Taught in the [linear-algebra series](https://jejjohnson.github.io/gaussx/tutorials/):** how the linear systems inside a solver are stored and solved, and preconditioners.
- **Taught in the [data assimilation series](https://jejjohnson.github.io/vardax/notebooks/tutorials/):** costs over a window of time, the adjoint of a model that runs through time, and ensembles in place of a gradient.
- **Taught in the [Gaussian-process series](https://jejjohnson.github.io/pyrox/tutorials/):** surrogates, non-Gaussian likelihoods, and placing sensors.
- **Kept in [pipekit](https://jejjohnson.github.io/pipekit/):** training loops, checkpoints, data loading and logging.
- **Not planned:** integer and combinatorial problems, linear programs, games between several players, and training across many machines.

(opt-build-list)=
## What has to be built first

Four notebooks carry a ⚒.

| For | What is missing | Issue |
| --- | --- | --- |
| 5.3 | Anderson acceleration of a fixed-point loop | [argminax#128](https://github.com/jejjohnson/argminax/issues/128) |
| 6.2 | a solver for general constraints, and quadratic programs | [argminax#130](https://github.com/jejjohnson/argminax/issues/130) |
| 6.3 | proximal steps, for costs with a corner | [argminax#131](https://github.com/jejjohnson/argminax/issues/131) |
| 6.4 | many starts in one batch, which only plumax has today | [argminax#132](https://github.com/jejjohnson/argminax/issues/132) |

The robust half of 6.3 and everything else on the page can be written with the code we have.
The small systems are a few lines each, and start inside their notebooks.

(opt-written)=
## Where the written pages go

The sidebar follows these contents: every notebook sits under the part and chapter it covers, with the number of its row, and a chapter without a notebook yet is only listed here. The guides stay under Guide.

One notebook and three guides exist already.
None is lost: the guides stay where they are, and the series takes over their examples.

| Written page | Goes into |
| --- | --- |
| [Walkthrough of the Bayesian learning rule](blr_walkthrough.ipynb) | 14.1 |
| [Quickstart](../guide/quickstart.md) | 1.2, 7.1, 9.1, 10.1 |
| [The Bayesian learning rule](../guide/blr.md) | 14.1 |
| [Bayesian optimisation](../guide/bayesopt.md) | 15.2 |
