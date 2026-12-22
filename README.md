## Requirements:

Packages:
- torch, torchvision
- astropy
- sunpy
- numpy
- scipy
- matplotlib

Anecdotally, HMI data requires <9GB of RAM and GONG requires <7GB.

## HMI LOS -> Brpt

The main script is nonbatchHMIPredict.py, which does non-batched predictions on one off images. This script takes a directory of M_720s files and produces, for every LOS observation that can be processed, a corresponding R, P, and T fits plus pngs. These are all written to hmiOut (changeable via the ``--out`` parameter)


As described in the paper, the model comes in two flavors: one that uses temporally adjacent (+/- 1 hour) observations and one that doesn't. They produce pretty similar results, and for HMI, there are no quality assurance issues with the data. The only difference is that you need the adjacent timestamps, which can limit what data gets produced (i.e., with n observations, you will get n-2 observations if you use adjacent observations.)

```
(env) $ ls losdata/
hmi.M_720s.20260703_000000_TAI.3.magnetogram.fits  hmi.M_720s.20260703_020000_TAI.3.magnetogram.fits  hmi.M_720s.20260703_040000_TAI.3.magnetogram.fits  hmi.M_720s.20260703_060000_TAI.3.magnetogram.fits
hmi.M_720s.20260703_010000_TAI.3.magnetogram.fits  hmi.M_720s.20260703_030000_TAI.3.magnetogram.fits  hmi.M_720s.20260703_050000_TAI.3.magnetogram.fits  hmi.M_720s.20260703_070000_TAI.3.magnetogram.fits

# Model with adjacent observations
(env) $ python nonbatchHMIPredict.py losdata/ --model lostime --weights models/massiveLatticeFinal/lostime_step1e3eight_21/model_best.pth

# Model with only one observation
(env) $ python nonbatchHMIPredict.py losdata/ --model los --weights models/massiveLatticeFinal/los_step1e3eight_21/model_best.pth
```

Additional information:
- You can safely run multiple copies at the same time across multiple GPUs; these will autosynchronize with a `.lock` file.
- ``--uct`` enables dumping the uncertainty in terms of the angles and norm
- ``-compuct`` enables dumping the uncertainty in terms of the resulting components

The script has two parameters that probably aren't worth playing with that have to do with post-processing where the components are smoothed:
- `--renormalize` renormalizes the vector after the smoothing is don
- `--gaussianSmooth`` changes the scale of the smoothing


## GONG LOS -> Brpt

The main script is nonbatchGongPredict.py, which does non-batched predictions on one off images. This script takes a timestamp and handles the downloading. 

For GONG, it is highly recommended you use the model that ingests *only* one observation by default. There is GONG data with incomplete data (marked as all 0s), and this
causes incorrect predictions in the model if it is one of the adjacent observations.

```
# Model with only one observation
(env) $ python nonbatchGongPredict.py --time 20260703_010000 --out gongPredict/ --model los --weights models/massiveLatticeFinal_gong/los_step1e4eight_13/model_best.pth

# Model with adjacent observations
(env) $ python nonbatchGongPredict.py --time 20260703_010000 --out gongPredict/ --model lostime --weights models/massiveLatticeFinal_gong/lostime_step1e4eight_13/model_best.pth
```

This data has more parameters due to the increased difficulty of the multi-site, multi-decade GONG archive:

General usage:
- `--time TIME`: what time to run (%Y%M%D_%H%M%S)
- `--out OUT`: where the output should go
- `--cachepath CACHEPATH`: where the GONG data is saved and cached
- `--model MODEL {los,lostime}`: what model to run
- `--weights WEIGHTS`: what weights to use

Input:
- `--site {merged,BB,CT,TD,BB,LE,ML,UD}`: which site to use (by default, it's the merged data)
- `--intensityfix`: some GONG data suffers from holes in the magnetograms, likely due to particularly strong Zeeman splitting. These are spotted via an empirical relationship between magnetic flux and continuum intensity, and then fixed by interpolation
- `--rotate90`: some data is stored rotated 90 degrees; this flag rotates the data
- `--storedvel`: some data from some sites is stored in terms of a velocity; this is turned into Mx cm^{-2} via a  0.352 Mx cm^{−2} m^{−1} s following Sudol and Harvey 2005
- `--blosflip`: some data from some sites has the polarity reversed; this flips the polarity
- `--limbsuppress LIMBSUPPRESS`: this trims off LIMBSUPPRESS pixels of limb
- `--powernorm POWERNORM`: this is an old flag that's kept in in case it's useful; this transforms the data with a power curve. Some GONG data stored in the velocity format had issues due to the different scale, and the powernorm let the model handle it

Post-processing:
- `--gaussianSmooth GAUSSIANSMOOTH`: same as HMI; gives the amount of smoothing (0.5px)
- `--renormalize`: same as HMI, whether to renormalize the data after smoothing each component

Output:
- `--uct`: same as HMI, enables dumping the angular and norm uncertainties
- `--compuct`: same as HMI, enables dumping the component uncertainties


