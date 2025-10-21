import uncertainties.unumpy as unp
import numpy as np
import pandas as pd


# Helpers useful to the user
# --------------------------
def data_out(cbdat, path=None, include_constants=False):
    """
    Save output from cbsyst.

    Parameters
    ----------
    cbdat : dict / Bunch
        The output from Csys, Bsys, ABsys or CBsys.
    path : str
        The file name (and path) where you want to
        save the data. If not provided, data are not
        saved to a file.

        The extension of the file determines the output
        format. Can be 'csv', 'xls', 'html, 'tex', or 'pkl'.
    include_constants : bool
        If True, include pK and alpha constants in output.

    Returns
    -------
    * pandas.DataFrame of output
    * Saves file (if specified)

    """
    # Convert cbdat to dictionary if it's a Bunch
    if isinstance(cbdat, Bunch):
        data_dict = dict(cbdat)
    else:
        data_dict = cbdat.copy()
    
    # Filter out constants if not requested
    if not include_constants:
        filtered_dict = {}
        for key, value in data_dict.items():
            # Exclude keys that contain 'pK' or 'alpha' (case-insensitive)
            if not ('pk' in key.lower() or 'alpha' in key.lower()):
                filtered_dict[key] = value
        data_dict = filtered_dict
    
    # Convert to DataFrame
    # Handle case where values might be arrays with uncertainties
    df_data = {}
    for key, value in data_dict.items():
        try:
            # Try to get nominal values if uncertainties are present
            df_data[key] = unp.nominal_values(value)
        except (AttributeError, TypeError):
            # If no uncertainties or other type, use as is
            df_data[key] = value
    
    df = pd.DataFrame(df_data)
    
    # Save to file if path is provided
    if path is not None:
        # Get file extension to determine format
        ext = path.split('.')[-1].lower()
        
        if ext == 'csv':
            df.to_csv(path, index=False)
        elif ext == 'xls' or ext == 'xlsx':
            df.to_excel(path, index=False)
        elif ext == 'html':
            df.to_html(path, index=False)
        elif ext == 'tex':
            df.to_latex(path, index=False)
        elif ext == 'pkl':
            df.to_pickle(path)
        else:
            # Default to CSV if extension not recognized
            df.to_csv(path, index=False)
    
    return df


# Programmatic helpers for code elsewhere
# ---------------------------------------

# Bunch modifies dict to allow item access using dot (.) operator
class Bunch(dict):
    def __init__(self, *args, **kwds):
        super(Bunch, self).__init__(*args, **kwds)
        self.__dict__ = self


def noms(*it):
    """
    Return nominal_values for provided objects.

    Parameters
    ----------
    *it : n objects
    """
    return [unp.nominal_values(i) for i in it]


def maxL(*it):
    """
    Calculate maximum length of provided items.

    Parameters
    ----------
    *it : objects
        Items of various lengths. Only lengths
        of iterables are returned.

    Returns
    -------
    Length of longest object (int).
    """
    m = set()
    for i in it:
        try:
            m.add(len(i))
        except TypeError:
            pass
    if len(m) > 0:
        return max(m)
    else:
        return 1


def cast_array(*it):
    """
    Recasts inputs into array of shape (len(it), maxL(*it))
    """
    new = np.zeros((len(it), maxL(*it)))
    for i, t in enumerate(it):
        new[i, :] = t
    return new


def NnotNone(*it):
    """
    Returns the number of elements of it tha are not None.

    Parameters
    ----------
    it : iterable
        iterable of elements that are either None, or not None

    Returns
    -------
    int
    """
    return sum([i is not None for i in it])


# pK <--> K converters
def ch(pK):
    """
    Convert pK to K
    """
    return np.power(10., np.multiply(pK, -1.))


def cp(K):
    """
    Convert K to pK
    """
    return -np.log10(K)


# Helpers for aspects of seawater chemistry
# -----------------------------------------
def prescorr(P, Tc, a0, a1, a2, b0, b1):
    """
    Calculate pressore correction factor for thermodynamic Ks.

    From Millero et al (2007, doi:10.1021/cr0503557)
    Eqns 38-40

    Usage:
    K_corr / K_orig = [output]
    Kcorr = [output] * K_orig
    """
    dV = a0 + a1 * Tc + a2 * Tc**2
    dk = (b0 + b1 * Tc) / 1000
    # factor of 1000 not mentioned in Millero,
    # but present in Zeebe book, and used in CO2SYS
    RT = 83.1451 * (Tc + 273.15)
    return np.exp((-dV + 0.5 * dk * P) * P / RT)


def swdens(TempC, Sal):
    """
    Seawater Density (kg / L) from Temp (C) and Sal (PSU)

    Chapter 5, Section 4.2 of Dickson, Sabine and Christian
    (2007, http://cdiac.ornl.gov/oceans/Handbook_2007.html)

    Parameters
    ----------
    TempC : array-like
        Temperature in celcius.
    Sal : array-like
        Salinity in PSU

    Returns
    -------
    Density in kg / L
    """
    # convert temperature to IPTS-68
    T68 = (TempC + 0.0002) / 0.99975
    pSMOW = (999.842594 +
             6.793952e-2 * T68 +
             -9.095290e-3 * T68**2 +
             1.001685e-4 * T68**3 +
             -1.120083e-6 * T68**4 +
             6.536332e-9 * T68**5)
    A = (8.24493e-1 +
         -4.0899e-3 * T68 +
         7.6438e-5 * T68**2 +
         -8.2467e-7 * T68**3 +
         5.3875e-9 * T68**4)
    B = (-5.72466e-3 +
         1.0227e-4 * T68 +
         -1.6546e-6 * T68**2)
    C = 4.8314e-4
    return (pSMOW + A * Sal + B * Sal**1.5 + C * Sal**2) / 1000


def calc_TS(Sal):
    """
    Calculate total Sulphur

    Morris, A. W., and Riley, J. P., Deep-Sea Research 13:699-705, 1966:
    this is .02824.*Sali./35. = .0008067.*Sali
    """
    a, b, c = (0.14, 96.062, 1.80655)
    return (a / b) * (Sal / c)  # mol/kg-SW


def calc_TF(Sal):
    """
    Calculate total Fluorine

    Riley, J. P., Deep-Sea Research 12:219-220, 1965:
    this is .000068.*Sali./35. = .00000195.*Sali
    """
    a, b, c = (0.000067, 18.998, 1.80655)
    return (a / b) * (Sal / c)  # mol/kg-SW


# def calc_TB(Sal):
#     """
#     Calculate total Boron

#     Lee, Kim, Byrne, Millero, Feely, Yong-Ming Liu. 2010.
#     Geochimica Et Cosmochimica Acta 74 (6): 1801-1811
#     """
#     a, b = (0.0004326, 35.)
#     return a * Sal / b


def calc_TB(Sal):
    """
    Calculate total Boron
    
    Directly from CO2SYS:
    Uppstrom, L., Deep-Sea Research 21:161-162, 1974:
    this is 0.000416 * Sal/35. = 0.0000119 * Sal
    TB(FF) = (0.000232 / 10.811) * (Sal / 1.80655) in mol/kg-SW
    """
    a, b = (0.0004157, 35.)
    return a * Sal / b


def calc_fH(TempK, Sal):
    # Same as CO2SYS
    # Takahashi et al, Chapter 3 in GEOSECS Pacific Expedition,
    # v. 3, 1982 (p. 80)

    a, b, c, d = (1.2948, -2.036e-3, 4.607e-4, -1.475e-6)
    return a + b * TempK + (c + d * TempK) * Sal**2


# Convert between pH scales
def calc_pH_scales(pHtot, pHfree, pHsws, pHNBS, TS, TF, TempK, Sal, Ks):
    """
    Calculate pH on all scales, given one.
    """

    # check if any pH scale is given.
    npH = NnotNone(pHfree, pHsws, pHtot, pHNBS)

    if npH == 1:
        # pH scale conversions
        FREEtoTOT = -np.log10((1 + TS / Ks.KSO4))
        SWStoTOT = -np.log10((1 + TS / Ks.KSO4) /
                             (1 + TS / Ks.KSO4 + TF / Ks.KF))
        fH = calc_fH(TempK, Sal)

        if pHtot is not None:
            return {'pHfree': pHtot - FREEtoTOT,
                    'pHsws': pHtot - SWStoTOT,
                    'pHNBS': pHtot - SWStoTOT - np.log10(fH)}
        elif pHsws is not None:
            return {'pHfree': pHsws + SWStoTOT - FREEtoTOT,
                    'pHtot': pHsws + SWStoTOT,
                    'pHNBS': pHsws - np.log10(fH)}
        elif pHfree is not None:
            return {'pHsws': pHfree + FREEtoTOT - SWStoTOT,
                    'pHtot': pHfree + FREEtoTOT,
                    'pHNBS': pHfree + FREEtoTOT - SWStoTOT - np.log10(fH)}
        elif pHNBS is not None:
            return {'pHsws': pHNBS + np.log10(fH),
                    'pHtot': pHNBS + np.log10(fH) + SWStoTOT,
                    'pHfree': pHNBS + np.log10(fH) + SWStoTOT - FREEtoTOT}
    else:
        return {}
