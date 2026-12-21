## Allesfitters

Allesfitters is a modified version of [Allesfitter](https://github.com/MNGuenther/allesfitter) \citep{allesfitter-paper, allesfitter-code} with many new features.

To achieve faster modeling, I replaced ellc \citep{ellc} with PyTransit \citep{Parviainen2015} and RadVel \citep{Fulton2018RadVel}, which significantly accelerates the modeling process. However, this also means that Allesfitters currently cannot fit flares, starspots, or binary systems.

The most notable feature of Allesfitters is its incorporation of one of the most realistic Rossiter-McLaughlin models, \cite{Hirano2011}.

Compared to the \cite{Ohta2005} model, the \cite{Hirano2011} model introduces more parameters, especially microturbulent velocities ($V_\xi$) and macroturbulent velocities ($V_\zeta$). Empirical relations give the centres of Gaussian priors on them (typically 1 km/s wide). No Gaia-ESO relations are used. **$V_\zeta$** (radial-tangential, the \cite{Hirano2011} convention): for $\log g \geq 4.0$, \cite{Doyle2014} inside its calibration (5200-6400 K; $\log g$ clipped to 4.0-4.6) and, outside it, the \cite{Valenti2005} slope (1/650 km/s per K) anchored to Doyle at the nearest edge; on the cool side this is VF05 re-zeroed to the Doyle solar value, which \cite{Doyle2014} (Sect. 4.1.2) show agrees with their relation below 5800 K, and above 6400 K it is an extrapolation (Doyle's quadratic itself is not extrapolated: its minimum is at 5195 K). For giants ($\log g < 3.5$), \cite{Carney2008} Eq. 5, $\zeta_{\rm RT} = -0.80\log g + 7.33$ (calibrated on giants with $T_{\rm eff} \leq 5000$ K). Between $\log g$ 3.5 and 4.0 the two are joined linearly in $\log g$. **$V_\xi$**: \cite{Bruntt2010} inside its range ($\log g > 4$, 5000-6500 K), as in \cite{Knudstrup2024}; elsewhere \cite{Adibekyan2012} Eq. 1 ($T_{\rm eff}$ clipped to its 4500-6500 K range); for giants \cite{Holtzman2015} Eq. 1, $\xi = 2.478 - 0.325\log g$. All joins are linear blends placed where both relations are inside their calibrations.


If you use this code, I would appreciate it if you cite \citep{allesfitter-paper, allesfitter-code, Wang2024}.
Enjoy!

Tutorial for Installation and Usage: [Colab Link](https://colab.research.google.com/drive/1djLmR8l9Ujg-Ll7OH0NoWbHNctCPz4_q?usp=sharing).

Notes:
1. Differential rotation and convective blueshifts have not been considered yet, but it will be added later along with other new features. Stay tuned!
<!-- 2. Tracit cannot run directly on Mac computers with Apple Silicon, but we can set up a Docker container to run it. (obsolete: the Hirano+2011 RM model is now self-contained, no tracit/Linux build needed) -->

<!-- Obsolete since the self-contained Hirano+2011 RM model replaced tracit: no Docker needed on Apple Silicon.
<details>

<summary>Running Allesfitters on Mac computers with Apple Silicon</summary>

1. Download docker desktop (Apple Silicon): https://www.docker.com/
2. Create a Webtop container by typing the following command in your terminal:
```bash
docker run -d --name=ubuntu-webtop --platform linux/amd64 -e PUID=$(id -u) -e PGID=$(id -g) -e TZ=America/New_York -p 3000:3000 -v $HOME/webtop-config:/config --shm-size="4gb" --restart unless-stopped lscr.io/linuxserver/webtop:ubuntu-xfce-4b039743-ls209
```
3. Open the container in Docker Desktop and install Allesfitters by following the instructions provided in the Colab notebook.
</details>
-->

<details>

<summary>Update Log</summary>

Mar 07, 2025: Updated README

</details>

<details>

<summary>Code for calculating $V_\xi$ and $V_\zeta$</summary>


```Python
# Same as allesfast/star/broadening.py (2026-12-20).
"""
Empirical micro- (xi) and macroturbulence (zeta) from Teff [K] and log g [cgs], in km/s,
for the Hirano+2011 RM model (zeta = radial-tangential macroturbulence; xi in the
b^2 = 2kT/m + xi^2 convention). No Gaia-ESO relations are used (removed 2026-12-20).

zeta (macroturbulence)
  log g >= 4.0 : Doyle et al. (2014) Eq. 8 inside 5200-6400 K (log g clipped to 4.0-4.6);
                 outside, Doyle at the nearest Teff edge + the Valenti & Fischer (2005)
                 slope (Teff - edge)/650. Cool side = VF05 re-zeroed to Doyle, which
                 Doyle+2014 Sect. 4.1.2 show agrees with Eq. 8 below 5800 K; hot side is
                 an extrapolation.
  log g <  3.5 : Carney et al. (2008) Eq. 5, zeta_RT = -0.80 log g + 7.33 (disk + halo
                 giants with Teff <= 5000 K; hotter giants are an extrapolation).
  3.5 - 4.0    : linear in log g between Carney(3.5) and the dwarf value at log g = 4.0.

xi (microturbulence)
  log g >= 4.2, 5250-6250 K : Bruntt et al. (2010), as in Knudstrup et al. (2024)
                              (Bruntt's own range: log g > 4.0, 5000-6500 K).
  other dwarfs/subgiants    : Adibekyan et al. (2012, A&A 547, A36) Eq. 1, Teff clipped
                              to its 4500-6500 K calibration (log g 3-5).
  log g <= 3.0              : Holtzman et al. (2015, APOGEE DR12) Eq. 1,
                              xi = 2.478 - 0.325 log g (fit to log g < 3.8, [M/H] > -1).
  blends (linear)           : Bruntt <-> Adibekyan over 5000-5250 K, 6250-6500 K and
                              log g 4.0-4.2; Holtzman <-> dwarf relation over log g 3.0-3.8.
                              Every blend lies inside both calibrations, so Bruntt is
                              never extrapolated.
"""

import numpy as np


def _clip(x, lo, hi):
    return min(max(x, lo), hi)


def _ramp(x, x0, x1):
    """0 at x <= x0, 1 at x >= x1, linear in between."""
    return _clip((x - x0) / (x1 - x0), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Macroturbulence (vmac / zeta)
# ---------------------------------------------------------------------------

VF05_SLOPE = 1.0 / 650.0   # km/s per K, Valenti & Fischer (2005): vmac = 3.98 + (Teff-5770)/650


def _vmac_doyle2014(teff, logg):
    """Doyle et al. (2014) Eq. 8, log g clipped to its 4.0-4.6 calibration."""
    t0, g0 = 5777, 4.44
    g = _clip(logg, 4.0, 4.6)
    return 3.21 + 2.33e-3*(teff - t0) + 2e-6*(teff - t0)**2 - 2*(g - g0)


def _vmac_dwarf(teff, logg):
    """Doyle inside 5200-6400 K, VF05 slope from the nearest Doyle edge outside."""
    edge = _clip(teff, 5200.0, 6400.0)
    return _vmac_doyle2014(edge, logg) + VF05_SLOPE * (teff - edge)


def _vmac_carney2008(logg):
    """Carney et al. (2008) Eq. 5, radial-tangential, giants."""
    return -0.80 * logg + 7.33


def estimate_vmac(teff, logg, feh=0.0):
    """Macroturbulence zeta (km/s). feh is accepted for API compatibility and unused."""
    if logg >= 4.0:
        v = _vmac_dwarf(teff, logg)
    elif logg < 3.5:
        v = _vmac_carney2008(logg)
    else:
        w = _ramp(logg, 3.5, 4.0)
        v = (1.0 - w) * _vmac_carney2008(3.5) + w * _vmac_dwarf(teff, 4.0)
    return max(float(v), 0.0)


# ---------------------------------------------------------------------------
# Microturbulence (vmic / xi)
# ---------------------------------------------------------------------------

def _vmic_bruntt2010(teff):
    """Bruntt et al. (2010); valid for log g > 4, 5000 < Teff < 6500 K."""
    t0 = 5700
    return 1.01 + 4.561e-4*(teff - t0) + 2.75e-7*(teff - t0)**2


def _vmic_adibekyan2012(teff, logg):
    """Adibekyan et al. (2012) Eq. 1 (HARPS FGK dwarfs, Teff 4500-6500 K, log g 3-5);
    Teff clipped to that range (the quadratic has its minimum near 4600 K)."""
    t = _clip(teff, 4500.0, 6500.0)
    return 9.185 - 3.161e-3*t + 3.436e-7*t**2 - 0.316*logg


def _vmic_holtzman2015(logg):
    """Holtzman et al. (2015) Eq. 1, APOGEE DR12 (log g < 3.8, [M/H] > -1)."""
    return 2.478 - 0.325 * logg


def _vmic_dwarf(teff, logg):
    """Bruntt inside its box, Adibekyan outside, joined by linear blends."""
    # blends lie where BOTH relations are inside their calibrations (Bruntt never extrapolated)
    w = (_ramp(teff, 5000.0, 5250.0) * (1.0 - _ramp(teff, 6250.0, 6500.0))
         * _ramp(logg, 4.0, 4.2))
    return w * _vmic_bruntt2010(teff) + (1.0 - w) * _vmic_adibekyan2012(teff, logg)


def estimate_vmic(teff, logg, feh=0.0):
    """Microturbulence xi (km/s). feh is accepted for API compatibility and unused."""
    w = _ramp(logg, 3.0, 3.8)
    v = (1.0 - w) * _vmic_holtzman2015(logg) + w * _vmic_dwarf(teff, logg)
    return max(float(v), 0.0)


teff, logg, feh = 3678, 4.5, 0.23   # feh is accepted but unused: none of the adopted relations has an [Fe/H] term
print("zeta = %.2f km/s, xi = %.2f km/s" % (estimate_vmac(teff, logg, feh), estimate_vmic(teff, logg, feh)))
```

</details>


<details>
<summary>References</summary>



```python
@ARTICLE{Doyle2014,
       author = {{Doyle}, Amanda P. and {Davies}, Guy R. and {Smalley}, Barry and {Chaplin}, William J. and {Elsworth}, Yvonne},
        title = "{Determining stellar macroturbulence using asteroseismic rotational velocities from Kepler}",
      journal = {\mnras},
     keywords = {asteroseismology, line: profiles, planets and satellites: fundamental parameters, stars: rotation, Astrophysics - Solar and Stellar Astrophysics},
         year = 2014,
        month = nov,
       volume = {444},
       number = {4},
        pages = {3592-3602},
          doi = {10.1093/mnras/stu1692},
archivePrefix = {arXiv},
       eprint = {1408.3988},
 primaryClass = {astro-ph.SR},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2014MNRAS.444.3592D},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
@ARTICLE{Valenti2005,
       author = {{Valenti}, Jeff A. and {Fischer}, Debra A.},
        title = "{Spectroscopic Properties of Cool Stars (SPOCS). I. 1040 F, G, and K Dwarfs from Keck, Lick, and AAT Planet Search Programs}",
      journal = {\apjs},
     keywords = {Catalogs, Stars: Abundances, Stars: Fundamental Parameters, Stars: Late-Type, Techniques: Spectroscopic},
         year = 2005,
        month = jul,
       volume = {159},
       number = {1},
        pages = {141-166},
          doi = {10.1086/430500},
       adsurl = {https://scixplorer.org/abs/2005ApJS..159..141V},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{Carney2008,
       author = {{Carney}, Bruce W. and {Gray}, David F. and {Yong}, David and {Latham}, David W. and {Manset}, Nadine and {Zelman}, Rachel and {Laird}, John B.},
        title = "{Rotation and Macroturbulence in Metal-Poor Field Red Giant and Red Horizontal Branch Stars}",
      journal = {\aj},
     keywords = {binaries: spectroscopic, Galaxy: halo, planetary systems, stars: kinematics, stars: Population II, stars: rotation, Astrophysics},
         year = 2008,
        month = mar,
       volume = {135},
       number = {3},
        pages = {892-906},
          doi = {10.1088/0004-6256/135/3/892},
archivePrefix = {arXiv},
       eprint = {0711.4984},
 primaryClass = {astro-ph},
       adsurl = {https://scixplorer.org/abs/2008AJ....135..892C},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{Adibekyan2012,
       author = {{Adibekyan}, V. Zh. and {Delgado Mena}, E. and {Sousa}, S.~G. and {Santos}, N.~C. and {Israelian}, G. and {Gonz{\'a}lez Hern{\'a}ndez}, J.~I. and {Mayor}, M. and {Hakobyan}, A.~A.},
        title = "{Exploring the {\ensuremath{\alpha}}-enhancement of metal-poor planet-hosting stars. The Kepler and HARPS samples}",
      journal = {\aap},
     keywords = {stars: abundances, planetary systems, Astrophysics - Earth and Planetary Astrophysics},
         year = 2012,
        month = nov,
       volume = {547},
          eid = {A36},
        pages = {A36},
          doi = {10.1051/0004-6361/201220167},
archivePrefix = {arXiv},
       eprint = {1209.6272},
 primaryClass = {astro-ph.EP},
       adsurl = {https://scixplorer.org/abs/2012A&A...547A..36A},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{Holtzman2015,
       author = {{Holtzman}, Jon A. and {Shetrone}, Matthew and {Johnson}, Jennifer A. and {Allende Prieto}, Carlos and {Anders}, Friedrich and {Andrews}, Brett and {Beers}, Timothy C. and {Bizyaev}, Dmitry and {Blanton}, Michael R. and {Bovy}, Jo and {Carrera}, Ricardo and {Chojnowski}, S. Drew and {Cunha}, Katia and {Eisenstein}, Daniel J. and {Feuillet}, Diane and {Frinchaboy}, Peter M. and {Galbraith-Frew}, Jessica and {Garc{\'\i}a P{\'e}rez}, Ana E. and {Garc{\'\i}a-Hern{\'a}ndez}, D.~A. and {Hasselquist}, Sten and {Hayden}, Michael R. and {Hearty}, Fred R. and {Ivans}, Inese and {Majewski}, Steven R. and {Martell}, Sarah and {Meszaros}, Szabolcs and {Muna}, Demitri and {Nidever}, David and {Nguyen}, Duy Cuong and {O'Connell}, Robert W. and {Pan}, Kaike and {Pinsonneault}, Marc and {Robin}, Annie C. and {Schiavon}, Ricardo P. and {Shane}, Neville and {Sobeck}, Jennifer and {Smith}, Verne V. and {Troup}, Nicholas and {Weinberg}, David H. and {Wilson}, John C. and {Wood-Vasey}, W.~M. and {Zamora}, Olga and {Zasowski}, Gail},
        title = "{Abundances, Stellar Parameters, and Spectra from the SDSS-III/APOGEE Survey}",
      journal = {\aj},
     keywords = {astronomical databases: miscellaneous, Galaxy: abundances, stars: abundances, surveys, Astrophysics - Astrophysics of Galaxies, Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Solar and Stellar Astrophysics},
         year = 2015,
        month = nov,
       volume = {150},
       number = {5},
          eid = {148},
        pages = {148},
          doi = {10.1088/0004-6256/150/5/148},
archivePrefix = {arXiv},
       eprint = {1501.04110},
 primaryClass = {astro-ph.GA},
       adsurl = {https://scixplorer.org/abs/2015AJ....150..148H},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{Knudstrup2024,
       author = {{Knudstrup}, E. and {Albrecht}, S.~H. and {Winn}, J.~N. and {Gandolfi}, D. and {Zanazzi}, J.~J. and {Persson}, C.~M. and {Fridlund}, M. and {Marcussen}, M.~L. and {Chontos}, A. and {Keniger}, M.~A.~F. and {Eisner}, N.~L. and {Bieryla}, A. and {Isaacson}, H. and {Howard}, A.~W. and {Hirsch}, L.~A. and {Murgas}, F. and {Narita}, N. and {Palle}, E. and {Kawai}, Y. and {Baker}, D.},
        title = "{Obliquities of exoplanet host stars: Nineteen new and updated measurements, and trends in the sample of 205 measurements}",
      journal = {\aap},
     keywords = {planets and satellites: dynamical evolution and stability, planets and satellites: formation, planet-star interactions, Astrophysics - Earth and Planetary Astrophysics},
         year = 2024,
        month = oct,
       volume = {690},
          eid = {A379},
        pages = {A379},
          doi = {10.1051/0004-6361/202450627},
archivePrefix = {arXiv},
       eprint = {2408.09793},
 primaryClass = {astro-ph.EP},
       adsurl = {https://scixplorer.org/abs/2024A&A...690A.379K},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{Bruntt2010,
       author = {{Bruntt}, H. and {Bedding}, T.~R. and {Quirion}, P. -O. and {Lo Curto}, G. and {Carrier}, F. and {Smalley}, B. and {Dall}, T.~H. and {Arentoft}, T. and {Bazot}, M. and {Butler}, R.~P.},
        title = "{Accurate fundamental parameters for 23 bright solar-type stars}",
      journal = {\mnras},
     keywords = {Astrophysics - Solar and Stellar Astrophysics},
         year = 2010,
        month = jul,
       volume = {405},
       number = {3},
        pages = {1907-1923},
          doi = {10.1111/j.1365-2966.2010.16575.x},
archivePrefix = {arXiv},
       eprint = {1002.4268},
 primaryClass = {astro-ph.SR},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2010MNRAS.405.1907B},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
@ARTICLE{Blanco2014iSpec,
       author = {{Blanco-Cuaresma}, S. and {Soubiran}, C. and {Heiter}, U. and {Jofr{\'e}}, P.},
        title = "{Determining stellar atmospheric parameters and chemical abundances of FGK stars with iSpec}",
      journal = {\aap},
     keywords = {stars: atmospheres, stars: abundances, methods: data analysis, Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Solar and Stellar Astrophysics},
         year = 2014,
        month = sep,
       volume = {569},
          eid = {A111},
        pages = {A111},
          doi = {10.1051/0004-6361/201423945},
archivePrefix = {arXiv},
       eprint = {1407.2608},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2014A&A...569A.111B},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}


@ARTICLE{Blanco2014HighResolutionSpectralLibrary,
       author = {{Blanco-Cuaresma}, S. and {Soubiran}, C. and {Jofr{\'e}}, P. and {Heiter}, U.},
        title = "{The Gaia FGK benchmark stars. High resolution spectral library}",
      journal = {\aap},
     keywords = {stars: atmospheres, stars: abundances, Galaxy: general, galaxies: stellar content, Astrophysics - Solar and Stellar Astrophysics, Astrophysics - Astrophysics of Galaxies, Astrophysics - Instrumentation and Methods for Astrophysics},
         year = 2014,
        month = jun,
       volume = {566},
          eid = {A98},
        pages = {A98},
          doi = {10.1051/0004-6361/201323153},
archivePrefix = {arXiv},
       eprint = {1403.3090},
 primaryClass = {astro-ph.SR},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2014A&A...566A..98B},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
@ARTICLE{Blanco2019iSpec,
       author = {{Blanco-Cuaresma}, Sergi},
        title = "{Modern stellar spectroscopy caveats}",
      journal = {\mnras},
     keywords = {techniques: spectroscopic, stars: abundances, stars: atmospheres, stars: fundamental parameters, Astrophysics - Solar and Stellar Astrophysics, Astrophysics - Instrumentation and Methods for Astrophysics},
         year = 2019,
        month = jun,
       volume = {486},
       number = {2},
        pages = {2075-2101},
          doi = {10.1093/mnras/stz549},
archivePrefix = {arXiv},
       eprint = {1902.09558},
 primaryClass = {astro-ph.SR},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2019MNRAS.486.2075B},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
@article{Parviainen2015,
  author = {Parviainen, Hannu},
  doi = {10.1093/mnras/stv894},
  journal = {MNRAS},
  number = {April},
  pages = {3233--3238},
  title = {{PYTRANSIT: fast and easy exoplanet transit modelling in PYTHON}},
  url = {http://mnras.oxfordjournals.org/cgi/doi/10.1093/mnras/stv894},
  volume = {450},
  year = {2015}
}
@ARTICLE{ellc,
       author = {{Maxted}, P.~F.~L.},
        title = "{ellc: A fast, flexible light curve model for detached eclipsing binary stars and transiting exoplanets}",
      journal = {\aap},
     keywords = {binaries: eclipsing, methods: data analysis, methods: numerical, Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Earth and Planetary Astrophysics, Astrophysics - Solar and Stellar Astrophysics},
         year = 2016,
        month = jun,
       volume = {591},
          eid = {A111},
        pages = {A111},
          doi = {10.1051/0004-6361/201628579},
archivePrefix = {arXiv},
       eprint = {1603.08484},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2016A&A...591A.111M},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{Fulton2018RadVel,
       author = {{Fulton}, Benjamin J. and {Petigura}, Erik A. and {Blunt}, Sarah and {Sinukoff}, Evan},
        title = "{RadVel: The Radial Velocity Modeling Toolkit}",
      journal = {\pasp},
     keywords = {Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Earth and Planetary Astrophysics},
         year = 2018,
        month = apr,
       volume = {130},
       number = {986},
        pages = {044504},
          doi = {10.1088/1538-3873/aaaaa8},
       eprint = {1801.01947},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2018PASP..130d4504F},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{allesfitter-paper,
 author = {{G{\"u}nther}, Maximilian N. and {Daylan}, Tansu},
 title = "{Allesfitter: Flexible Star and Exoplanet Inference from Photometry and Radial Velocity}",
 journal = {\apjs},
 keywords = {Exoplanets, Binary stars, Stellar flares, Bayesian statistics, Astronomy software, Starspots, Astronomy data modeling, 498, 154, 1603, 1900, 1855, 1572, 1859, Astrophysics - Earth and Planetary Astrophysics, Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - Solar and Stellar Astrophysics},
 year = 2021,
 month = may,
 volume = {254},
 number = {1},
 eid = {13},
 pages = {13},
 doi = {10.3847/1538-4365/abe70e},
 archivePrefix = {arXiv},
 eprint = {2003.14371},
 primaryClass = {astro-ph.EP},
 adsurl = {https://ui.adsabs.harvard.edu/abs/2021ApJS..254...13G},
 adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@MISC{allesfitter-code,
 author = {{G{\"u}nther}, Maximilian~N. and {Daylan}, Tansu},
 title = "{Allesfitter: Flexible Star and Exoplanet Inference From Photometry and Radial Velocity}",
 keywords = {Software },
 howpublished = {Astrophysics Source Code Library},
 year = 2019,
 month = mar,
 archivePrefix = "ascl",
 eprint = {1903.003},
 adsurl = {http://adsabs.harvard.edu/abs/2019ascl.soft03003G},
 adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}


@ARTICLE{Hirano2011,
       author = {{Hirano}, Teruyuki and {Suto}, Yasushi and {Winn}, Joshua N. and {Taruya}, Atsushi and {Narita}, Norio and {Albrecht}, Simon and {Sato}, Bun'ei},
        title = "{Improved Modeling of the Rossiter-McLaughlin Effect for Transiting Exoplanets}",
      journal = {\apj},
     keywords = {planets and satellites: general, planets and satellites: formation, stars: rotation, techniques: radial velocities, techniques: spectroscopic, Astrophysics - Earth and Planetary Astrophysics, Astrophysics - Solar and Stellar Astrophysics},
         year = 2011,
        month = dec,
       volume = {742},
       number = {2},
          eid = {69},
        pages = {69},
          doi = {10.1088/0004-637X/742/2/69},
archivePrefix = {arXiv},
       eprint = {1108.4430},
 primaryClass = {astro-ph.EP},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2011ApJ...742...69H},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{Hjorth2021,
       author = {{Hjorth}, Maria and {Albrecht}, Simon and {Hirano}, Teruyuki and {Winn}, Joshua N. and {Dawson}, Rebekah I. and {Zanazzi}, J.~J. and {Knudstrup}, Emil and {Sato}, Bun'ei},
        title = "{A backward-spinning star with two coplanar planets}",
      journal = {Proceedings of the National Academy of Science},
     keywords = {Astrophysics - Earth and Planetary Astrophysics, Astrophysics - Solar and Stellar Astrophysics},
         year = 2021,
        month = feb,
       volume = {118},
       number = {8},
          eid = {e2017418118},
        pages = {e2017418118},
          doi = {10.1073/pnas.2017418118},
archivePrefix = {arXiv},
       eprint = {2102.07677},
 primaryClass = {astro-ph.EP},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2021PNAS..11817418H},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{KnudstrupAlbrecht2022,
       author = {{Knudstrup}, E. and {Albrecht}, S.~H.},
        title = "{Orbital alignment of HD 332231 b. The warm Saturn HD 332231 b/TOI-1456 b travels on a well-aligned, circular orbit around a bright F8 dwarf}",
      journal = {\aap},
     keywords = {methods: observational, techniques: spectroscopic, techniques: photometric, planet-star interactions, planets and satellites: dynamical evolution and stability, Astrophysics - Earth and Planetary Astrophysics, Astrophysics - Solar and Stellar Astrophysics},
         year = 2022,
        month = apr,
       volume = {660},
          eid = {A99},
        pages = {A99},
          doi = {10.1051/0004-6361/202142726},
archivePrefix = {arXiv},
       eprint = {2111.14968},
 primaryClass = {astro-ph.EP},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2022A&A...660A..99K},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{Ohta2005,
       author = {{Ohta}, Yasuhiro and {Taruya}, Atsushi and {Suto}, Yasushi},
        title = "{The Rossiter-McLaughlin Effect and Analytic Radial Velocity Curves for Transiting Extrasolar Planetary Systems}",
      journal = {\apj},
     keywords = {Stars: Planetary Systems, Stars: Individual: Henry Draper Number: HD 209458, Techniques: Spectroscopic, Astrophysics},
         year = 2005,
        month = apr,
       volume = {622},
       number = {2},
        pages = {1118-1135},
          doi = {10.1086/428344},
archivePrefix = {arXiv},
       eprint = {astro-ph/0410499},
 primaryClass = {astro-ph},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2005ApJ...622.1118O},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

@ARTICLE{Wang2024,
       author = {{Wang}, Xian-Yu and {Rice}, Malena and {Wang}, Songhu and {Kanodia}, Shubham and {Dai}, Fei and {Logsdon}, Sarah E. and {Schweiker}, Heidi and {Teske}, Johanna K. and {Butler}, R. Paul and {Crane}, Jeffrey D. and {Shectman}, Stephen and {Quinn}, Samuel N. and {Kostov}, Veselin and {Osborn}, Hugh P. and {Goeke}, Robert F. and {Eastman}, Jason D. and {Shporer}, Avi and {Rapetti}, David and {Collins}, Karen A. and {Watkins}, Cristilyn N. and {Relles}, Howard M. and {Ricker}, George R. and {Seager}, Sara and {Winn}, Joshua N. and {Jenkins}, Jon M.},
        title = "{Single-star Warm-Jupiter Systems Tend to Be Aligned, Even around Hot Stellar Hosts: No T $_{eff}${\textendash}{\ensuremath{\lambda}} Dependency}",
      journal = {\apjl},
     keywords = {Planetary alignment, Exoplanet dynamics, Exoplanet evolution, Star-planet interactions, Exoplanets, Planetary theory, Exoplanet systems, Exoplanet astronomy, Planetary dynamics, Hot Jupiters, 1243, 490, 491, 2177, 498, 1258, 484, 486, 2173, 753, Astrophysics - Earth and Planetary Astrophysics},
         year = 2024,
        month = sep,
       volume = {973},
       number = {1},
          eid = {L21},
        pages = {L21},
          doi = {10.3847/2041-8213/ad7469},
archivePrefix = {arXiv},
       eprint = {2408.10038},
 primaryClass = {astro-ph.EP},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2024ApJ...973L..21W},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

```
</details>
