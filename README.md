## Allesfitters

Allesfitters is a modified version of [Allesfitter](https://github.com/MNGuenther/allesfitter) \citep{allesfitter-paper, allesfitter-code} with many new features.

To achieve faster modeling, I replaced ellc \citep{ellc} with PyTransit \citep{Parviainen2015} and RadVel \citep{Fulton2018RadVel}, which significantly accelerates the modeling process. However, this also means that Allesfitters currently cannot fit flares, starspots, or binary systems.

The most notable feature of Allesfitters is its incorporation of one of the most realistic Rossiter-McLaughlin models, \cite{Hirano2011}.

Compared to the \cite{Ohta2005} model, the \cite{Hirano2011} model introduces more parameters, especially microturbulent velocities ($V_\xi$) and macroturbulent velocities ($V_\zeta$). Some empirical relations can be used to calculate these parameters, followed by applying Gaussian priors on them (typically 1 km/s). For $V_\xi$, the relation of \cite{Bruntt2010} is used inside its valid range, and the Gaia-ESO Survey relation outside it \citep{Blanco2014HighResolutionSpectralLibrary, Blanco2014iSpec, Blanco2019iSpec}. For $V_\zeta$ of dwarfs and subgiants ($\log g \geq 3.5$), the relation of \cite{Doyle2014} is used inside its calibration (5200-6400 K; $\log g$ clipped to 4.0-4.6). Outside it, the \cite{Valenti2005} slope (1/650 km/s per K) is anchored to \cite{Doyle2014} at the nearest edge, so $V_\zeta$ is continuous and decreases toward cool stars. On the cool side this is \cite{Valenti2005} re-zeroed to the Doyle solar value (3.21 km/s), which \cite{Doyle2014} (Sect. 4.1.2) show agrees with their relation below 5800 K; above 6400 K it is an extrapolation. Doyle's quadratic itself is not extrapolated: it has its minimum at 5195 K and would rise again toward cool stars (8.3 km/s at 3500 K). The Gaia-ESO $V_\zeta$ relation is kept only for giants ($\log g < 3.5$); for cool dwarfs it also rises (6.9 km/s at 3500 K). $V_\zeta$ here is the radial-tangential macroturbulence of \cite{Hirano2011}.

<p align="center"><img src="figures/vmac_teff.png" width="640" alt="Adopted macroturbulence V_zeta versus Teff for log g = 4.0, 4.44 and 4.7, compared with the previous Doyle + GES relation, Doyle+2014 extrapolated, and raw Valenti & Fischer 2005"></p>

*Adopted $V_\zeta(T_{\rm eff})$ for three surface gravities (blue), with the previous Doyle + GES relation (dashed), Doyle+2014 extrapolated outside its calibration (dotted), and raw Valenti & Fischer (2005) (dash-dot). The shaded band is the Doyle+2014 calibration range; outside it the curves follow the VF05 slope from the Doyle edge value.*

If you use this code, I would appreciate it if you cite \citep{allesfitter-paper, allesfitter-code, Wang2024}.
Enjoy!

Tutorial for Installation and Usage: [Colab Link](https://colab.research.google.com/drive/1djLmR8l9Ujg-Ll7OH0NoWbHNctCPz4_q?usp=sharing).

Notes:
1. Differential rotation and convective blueshifts have not been considered yet, but it will be added later along with other new features. Stay tuned!
2. Tracit cannot run directly on Mac computers with Apple Silicon, but we can set up a Docker container to run it.

<details>

<summary>Running Allesfitters on Mac computers with Apple Silicon</summary>

1. Download docker desktop (Apple Silicon): https://www.docker.com/
2. Create a Webtop container by typing the following command in your terminal:
```bash
docker run -d --name=ubuntu-webtop --platform linux/amd64 -e PUID=$(id -u) -e PGID=$(id -g) -e TZ=America/New_York -p 3000:3000 -v $HOME/webtop-config:/config --shm-size="4gb" --restart unless-stopped lscr.io/linuxserver/webtop:ubuntu-xfce-4b039743-ls209
```
3. Open the container in Docker Desktop and install Allesfitters by following the instructions provided in the Colab notebook.
</details>

<details>

<summary>Update Log</summary>

Mar 07, 2025: Updated README

</details>

<details>

<summary>Code for calculating $V_\xi$ and $V_\zeta$</summary>


```Python
# Adapted from iSpec (https://github.com/marblestation/iSpec/blob/d21ee5125fb170d09353e937b24ff0b0049a0224/ispec/common.py#L1027)
# and allesfast/star/broadening.py (2026-12-20). All velocities in km/s.
import numpy as np

### vmac (zeta, radial-tangential)
VF05_SLOPE = 1.0 / 650.0   # km/s per K, Valenti & Fischer (2005): vmac = 3.98 + (Teff-5770)/650

def _vmac_doyle2014_clipped(teff, logg):
    # Doyle et al. (2014) Eq. 8; calibrated for 5200-6400 K, logg 4.0-4.6 (logg clipped here)
    # https://ui.adsabs.harvard.edu/abs/2014MNRAS.444.3592D/abstract
    t0, g0 = 5777, 4.44
    g = min(max(logg, 4.0), 4.6)
    return 3.21 + 2.33e-3*(teff - t0) + 2e-6*(teff - t0)**2 - 2*(g - g0)

def _vmac_ges(teff, logg, feh):
    # Gaia-ESO Survey (M. Bergemann), as implemented in iSpec; used here for giants only
    t0, g0 = 5500, 4.0
    if logg >= 3.5:
        if teff >= 5000:
            return 3*(1.15 + 7e-4*(teff-t0) + 1.2e-6*(teff-t0)**2 - 0.13*(logg-g0) + 0.13*(logg-g0)**2 - 0.37*feh - 0.07*feh**2)
        return 3*(1.15 + 2e-4*(teff-t0) + 3.95e-7*(teff-t0)**2 - 0.13*(logg-g0) + 0.13*(logg-g0)**2)
    return 3*(1.15 + 2.2e-5*(teff-t0) - 0.5e-7*(teff-t0)**2 - 0.1*(logg-g0) + 0.04*(logg-g0)**2 - 0.37*feh - 0.07*feh**2)

def estimate_vmac(teff, logg, feh):
    """logg >= 3.5: Doyle2014 inside 5200-6400 K; outside, Doyle at the nearest edge plus the
    VF05 slope (cool side = VF05 re-zeroed to the 3.21 km/s Sun, Doyle+2014 Sect. 4.1.2;
    hot side = extrapolation). logg < 3.5: GES."""
    if logg < 3.5:
        return max(float(_vmac_ges(teff, logg, feh)), 0.0)
    edge = min(max(teff, 5200.0), 6400.0)
    return max(float(_vmac_doyle2014_clipped(edge, logg) + VF05_SLOPE*(teff - edge)), 0.0)

### vmic (xi)
def _vmic_bruntt2010(teff, logg, feh):
    # Bruntt et al. (2010); valid for logg > 4, 5000 < Teff < 6500 K
    # https://ui.adsabs.harvard.edu/abs/2010MNRAS.405.1907B/abstract
    if logg < 4 or teff < 5000 or teff > 6500:
        return np.nan
    t0 = 5700
    return 1.01 + 4.561e-4*(teff - t0) + 2.75e-7*(teff - t0)**2

def _vmic_ges(teff, logg, feh):
    # Gaia-ESO Survey (M. Bergemann); dwarfs: Teff floored at 5000 K
    t0, g0 = 5500, 4.0
    if logg >= 3.5:
        t = max(teff, 5000)
        return 1.05 + 2.51e-4*(t-t0) + 1.5e-7*(t-t0)**2 - 0.14*(logg-g0) - 0.005*(logg-g0)**2 + 0.05*feh + 0.01*feh**2
    return 1.25 + 4.01e-4*(teff-t0) + 3.1e-7*(teff-t0)**2 - 0.14*(logg-g0) - 0.005*(logg-g0)**2 + 0.05*feh + 0.01*feh**2

def estimate_vmic(teff, logg, feh):
    """Bruntt2010 inside its range, GES outside."""
    v = _vmic_bruntt2010(teff, logg, feh)
    if np.isnan(v):
        v = _vmic_ges(teff, logg, feh)
    return max(float(v), 0.0)


teff, logg, feh = 3678, 4.5, 0.23
print('vmac = %.2f km/s, vmic = %.2f km/s' % (estimate_vmac(teff, logg, feh), estimate_vmic(teff, logg, feh)))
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
