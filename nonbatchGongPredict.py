import os
import astropy.io.fits as fits
import os
import sys
import torch
from torch import nn
from torchvision.transforms.functional import gaussian_blur
import unet
from scipy.interpolate import RBFInterpolator
import numpy as np
import sunpy.map
import astropy.units as u
import datetime
import matplotlib.pyplot as plt
import pdb
import time
import argparse
import scipy.ndimage 


def hmits2GongRemoteIntensity(ts, site="merged"):
    """
    Given:
        ts: a timestamp in HMI format
        site: a GONG site (or merged for merged data)
    Return:
        url for the corresponding gong magnetogram
    """
    # e.g., https://gong2.nso.edu/vmb/archive/bzi/200301/ML030108.mag/mlbzi030108t2055.fits.gz

    year4 = ts[:4]
    year2 = year4[2:]
    month = ts[4:6]
    day = ts[6:8]
    hour = ts[9:11]
    minute = ts[11:13]

    if site == "merged":
        pdb.set_trace()

    else:
        #https://gong2.nso.edu/vmb/archive/izi/200310/TD031017.int/tdizi031017t0817.fits.gz

        url = "https://gong2.nso.edu/vmb/archive/izi/"
        url += year4+month+"/"
        url += site
        url += year2+month+day+".int/"
        url += site.lower()+"izi"
        url += year2+month+day+"t"
        url += hour+minute+".fits.gz"
    return url



def hmits2GongRemote(ts, site="merged"):
    """
    Given:
        ts: a timestamp in HMI format
        site: a GONG site (or merged for merged data)
    Return:
        url for the corresponding gong magnetogram
    """
    # e.g., https://gong2.nso.edu/vmb/archive/bzi/200301/ML030108.mag/mlbzi030108t2055.fits.gz

    year4 = ts[:4]
    year2 = year4[2:]
    month = ts[4:6]
    day = ts[6:8]
    hour = ts[9:11]
    minute = ts[11:13]

    if site == "merged":
        url = "https://gong2.nso.edu/oDM/bzi/"
        url += year4+month+"/"
        url += "mrbzi"
        url += year2+month+day+"/"
        url += "mrbzi"
        url += year2+month+day+"t"
        url += hour+minute+".fits.gz"

    else:
        url = "https://gong2.nso.edu/vmb/archive/bzi/"
        url += year4+month+"/"
        url += site
        url += year2+month+day+".mag/"
        url += site.lower()+"bzi"
        url += year2+month+day+"t"
        url += hour+minute+".fits.gz"
    return url


def packFits(outFn, imageData, header0, comp_level=-1.0):
    data = [fits.PrimaryHDU(data=None, header=None)]
    if len(imageData.shape) == 2 or imageData.shape[2] == 1:
        data += [fits.ImageHDU(data=imageData, header=header0)]
    else:
        for c in range(imageData.shape[2]):
            data += [fits.ImageHDU(data=imageData[:,:,c], header=header0)]
                
    hdul = fits.HDUList(data)
    hdul.writeto(outFn, overwrite=True)
    # quantize to the nearest Gauss; even this is probably overly precise
    com = "fpack -F -Y -q %f %s" % (comp_level, outFn)
    os.system(com)


def ts2dt(ts):
    """Given HMI ts, return datetime, stripping TAIs as needed"""
    if ts.endswith("_TAI"): ts = ts.replace("_TAI","")
    return datetime.datetime.strptime(ts, "%Y%m%d_%H%M%S")

def dt2ts(dt):
    """Given datetime, return a HMI ts"""
    return dt.strftime("%Y%m%d_%H%M%S")


def brpt2c(x, sc=1000):
    x = np.clip(ssqrt(x) / sc**0.5, -1, 1) # -> [-1,1]
    return (x+1)/2

def getMuLatLon(HMIMap):
    """Given a HMI map, return mu lat lon"""
    H, W = HMIMap.data.shape[0], HMIMap.data.shape[1]
    HMIX, HMIY = np.meshgrid(np.array(range(W)), np.array(range(H)))
    sc = HMIMap.pixel_to_world(HMIX*u.pix, HMIY*u.pix) 
    frac = sc.heliocentric.cylindrical.rho / sc.rsun.to(u.m)
    mu = (1-frac**2)**0.5
    lat = sc.heliographic_stonyhurst.lat.deg
    lon = sc.heliographic_stonyhurst.lon.deg
    return mu.value, lat, lon


def padTo1024(data, padVal=0):
    """
    Given:
        - data: image data
        - padVal: the value to pad
    Return:
        - padded data
    """
    H, W = data.shape[0], data.shape[1]
    remH, remW = 1024 - H, 1024 - W
    topPad, leftPad = remH // 2, remW // 2
    botPad, rightPad = remH - topPad, remW - leftPad
    padData = np.pad(data, ((topPad, botPad), (leftPad, rightPad)), 
                      mode='constant', constant_values=(padVal,))
    return padData

def depadFrom1024(padData, origData):
    H, W = origData.shape[0], origData.shape[1]
    remH, remW = 1024 - H, 1024 - W
    topPad, leftPad = remH // 2, remW // 2
    return padData[topPad:(topPad+H), leftPad:(leftPad+W)]

def stageData(args, urlFn=hmits2GongRemote):
    """Given the args (from argparse), stage the data"""
    if not os.path.exists(args.cachepath):
        os.makedirs(args.cachepath)

    # 1 timestamp if it's a LOS model else 3
    numTimestamps = 1 if args.model == "los" else 3

    dtReference = ts2dt(args.time)
    td1Hour = datetime.timedelta(hours=1)
    if numTimestamps == 1:
        dtDownload = [dtReference] 
    else:
        dtDownload = [dtReference-td1Hour, dtReference, dtReference+td1Hour]

    # download the files
    localFiles = []
    for ts in dtDownload:
        #remote = hmits2GongRemote(dt2ts(ts), site=args.site)
        remote = urlFn(dt2ts(ts), site=args.site)
        filename = os.path.split(remote)[1]
        local = os.path.join(args.cachepath, filename)
        if os.path.exists(local):
            print("%s exists, ignoring" % filename)
            localFiles.append(local)
            continue
        os.system("wget %s -O %s" % (remote, local))
        if os.path.getsize(local) == 0:
            os.remove(local)

        if os.path.exists(local):
            localFiles.append(local)
    return localFiles




def getAlignedMeta(gongLOSFits, ts, params):
    fitsBase = params['registrationFits']

    registrationFiles = sorted(os.listdir(fitsBase))
    queryDt = ts2dt(ts)
    registrationDts = [ts2dt(fn.split(".")[2]).replace(year=queryDt.year) for fn in registrationFiles]
    dists = []
    for dt in registrationDts:
        distBack = abs((dt-queryDt).total_seconds())
        distOtherYear = abs((queryDt - dt.replace(year=queryDt.year+1)).total_seconds())
        dists.append(min(distBack, distOtherYear))

    closest = min(range(len(dists)), key=lambda k: dists[k])
    registrationFileUse = registrationFiles[closest]
    print("aligned %s => %s" % (ts, registrationFileUse))

    hmiMu, hmiLat, hmiLon = getMuLatLon(sunpy.map.Map(os.path.join(fitsBase, registrationFileUse)))
    hmiMask = np.isfinite(hmiMu) & np.isfinite(hmiLat) & np.isfinite(hmiLon)
   
    hmiMu[~hmiMask] = 0
    hmiLat[~hmiMask] = 0
    hmiLon[~hmiMask] = 0

    gongLOS = gongLOSFits[0].data[::-1, ::-1]
    if params['rotate90']:
        gongLOS = gongLOS.T

    gongMask = scipy.ndimage.binary_closing(np.abs(gongLOS)>1, np.ones((3,3)))
    gongMx, gongMy = np.meshgrid(np.arange(gongMask.shape[0]), np.arange(gongMask.shape[1]))
    hmiMx, hmiMy = np.meshgrid(np.arange(hmiMask.shape[0]), np.arange(hmiMask.shape[1]))

    if 'radius' in gongLOSFits[0].header:
        gongRadiusPx = gongLOSFits[0].header['radius'] * (180*3600) / np.pi / 2.5
    else:
        gongRadiusPx = (np.sum(hmiMask)/np.pi)**0.5

    if np.sum(gongMask) == 0:
        pdb.set_trace()
    scale = np.sum(hmiMask)**0.5 / (np.sum(gongMask)**0.5)
    gongCx, gongCy = np.mean(gongMx[gongMask]), np.mean(gongMy[gongMask])
    hmiCx, hmiCy = np.mean(hmiMx[hmiMask]), np.mean(hmiMy[hmiMask])

    xf = np.array([
        [scale, 0, -(gongCx * scale - hmiCx)], 
        [0, scale, -(gongCy * scale - hmiCy)],
        ])

    print(xf)
    print(gongLOS.shape)

    gongWarp = lambda x: scipy.ndimage.affine_transform(
                x, xf, output_shape=(gongLOS.shape[0], gongLOS.shape[1]), order=1)

    cxDistance = padTo1024(gongMx-gongCx)
    cyDistance = padTo1024(gongMy-gongCy)
    gongMu = padTo1024(gongWarp(hmiMu))
    gongLat = padTo1024(gongWarp(hmiLat), -0)
    gongLon = padTo1024(gongWarp(hmiLon), -0)
    gongMask = padTo1024(gongWarp(hmiMask.astype(float))>0.5)

    gongLon[gongLon<-360] = 0
    gongLat[gongLat<-360] = 0

    return {'mu': gongMu.astype(np.float32), 'lat': gongLat.astype(np.float32), 
            'lon': gongLon.astype(np.float32), 'mask': gongMask.astype(np.float32),
            'cxd': cxDistance, 'cyd': cyDistance, 'gongRadiusPx': gongRadiusPx}


class UNetWrapperVecHybridLattice(nn.Module):
    def __init__(self, nIn, options="lostime", bins=80):
        super().__init__()
        self.options = options
        if self.options == "lostime":
            assert(nIn == 7)
        elif self.options == "los":
            assert(nIn == 5)

        print("Setting up %s model with %d inputs" % (self.options, nIn))
        self.bins = bins
    
        # B: angle logits, 
        # B: norm logits
        # B*3: angle corrections
        # B: norm correction
        self.model = unet.UNet(nIn, 6*self.bins, batchnorm=False)

        self.angleLattice = torch.from_numpy(fibonacciLattice(self.bins).astype(np.float32))
        self.normBasis = torch.linspace(0,5**0.5,self.bins)**2

    def forward(self, x):

        if self.options == "lostime":
            pass
        elif self.options == "los":
            ind = [0,-4,-3,-2,-1]
            if len(x.shape) == 4:
                x = x[:,ind,:,:]
            else:
                x = x[:,ind,:,:]

        # pred is N 6B H W
        pred = self.model(x)

        angleLattice, normBasis = self.angleLattice.to(pred.device), self.normBasis.to(pred.device)

        B = self.bins

        angleLogits = pred[:, :B, :, :]
        normLogits = pred[:, B:(2*B), :, :]

        pred[:, (2*B):(5*B), :, :] += torch.reshape(angleLattice, (1, -1, 1, 1))
        angleCorrect = pred[:, (2*B):(5*B), :, :]

        # N B H W
        pred[:, (5*B):, :, :] +=  normBasis[None, :, None, None]
        normCorrect = pred[:, (5*B):, :, :]

        return angleLogits, normLogits, angleCorrect, normCorrect, angleLattice, normBasis


def fibonacciLattice(n):
    goldenRatio = (1 + 5**0.5)/2
    i = np.arange(0, n)
    theta = 2 *np.pi * i / goldenRatio
    phi = np.arccos(1 - 2*(i+0.5)/n)
    p = np.zeros((n,3))
    p[:,0] = np.cos(theta) * np.sin(phi)
    p[:,1] = np.sin(theta) * np.sin(phi)
    p[:,2] = np.cos(phi)
    return p

def getMedianBin(L):
    #given NxBxHxW logits L, produce NxHxW giving median bin
    #cumulative probability
    CP = torch.cumsum(nn.functional.softmax(L, dim=1), dim=1)
    return torch.argmin(torch.abs(CP-0.5), dim=1)

def ssqrt(x):
    return np.sign(x)*np.abs(x)**0.5

def triangleNoiseLike(tensor):
    # Original numpy
    # a, b, c  = -sqrt(6), sqrt(6), 0
    # U = np.random.random(shape) #random uniform on [0,1]
    #    sc = 6**0.5  #scale to make std = 1
    #    Equivalent to np.random.triangular(-sc, 0, sc, size=shape)
    # return np.where(
    #        U < 0.5, # U < (c-a)/(b-a) => U < (0--sc) / (sc--sc) -> U < 1/2
    #        -sc+(U*2*sc*sc)**0.5, # U * (b-a) * (c-a) = U * (sc--sc) * (0--sc)
    #        sc-((1-U)*2*sc*sc)**0.5 # U * (b-a) * (b-c) = U * (sc--sc) * (sc-0)
    #        )
    sc = 6**0.5
    U = torch.rand(tensor.shape, device=tensor.device)
    return torch.where( U < 0.5, -sc+(U*2*sc*sc)**0.5, sc-((1-U)*2*sc*sc)**0.5 )
                    


def latticeRANSACFilter(lattice, indices, sz, thresh=45):
    #lattice is K x 3
    #indices is B H W, each element from 0 to K-1
    B, H, W = indices.shape
    K, _ = lattice.shape

    pairAngle = torch.rad2deg(torch.arccos(torch.clamp(lattice@lattice.T, -1, 1)))

    sumFilter = torch.ones((1,1,sz,sz)).to(indices.device)
    avgFilter = sumFilter / (sz*sz)

    distanceAvg = torch.zeros((B, K, H, W)).to(indices.device)

    for ki in range(K):
        angleKiLookup = pairAngle[ki,:] # distance to the kith lattice
        distanceKi = angleKiLookup[indices]

        # count number of pixels within threshold and average distance
        withinKi = torch.nn.functional.conv2d((distanceKi[:,None,:,:] > thresh).float(), sumFilter, padding=sz//2)
        avgDistanceKi = torch.nn.functional.conv2d(distanceKi[:,None,:,:], avgFilter, padding=sz//2)

        distanceAvg[:, ki, :, :] = withinKi[:,0,:,:] + (avgDistanceKi[:,0,:,:] / 180)

    return torch.argmin(distanceAvg, dim=1)


def parseArgs():
    parser = argparse.ArgumentParser(prog='train')
    parser.add_argument("--time", default="")
    parser.add_argument("--site", default="merged", choices=['merged','BB','CT','TD','BB','LE','ML','UD'])
    parser.add_argument("--out", default="./")
    parser.add_argument("--cachepath", default="gongCache/")
    parser.add_argument("--model", default="lostime")
    parser.add_argument("--intensityfix", default=False, action='store_true')
    parser.add_argument("--weights", default="models/massiveLatticeFinal_gong/lostime_step1e4eight_13/model_best.pth")
    parser.add_argument("--gaussianSmooth", default=0.5, type=float)
    parser.add_argument("--powernorm", default=1.0, type=float)
    parser.add_argument("--renormalize", default=False, action="store_true")
    parser.add_argument("--rotate90", default=False, action='store_true')
    parser.add_argument("--storedvel", default=False, action='store_true')
    parser.add_argument("--blosflip", default=False, action='store_true')
    parser.add_argument("--uct", default=False, action='store_true')
    parser.add_argument("--compuct", default=False, action='store_true')
    parser.add_argument("--limbsuppress", default=0, type=int)
    return parser.parse_args()

def siteDependentDefaults(args):
    sitesToSignFlip = ['ML', 'UD', 'TD']
    if args.site == "merged":
        return args
    else:
        args.storedvel = True
        args.limbsuppress = 10
        args.rotate90 = True
        if args.site in sitesToSignFlip:
            args.blosflip = True
        return args

def quickInterpolate(Z, invalidMask, interpolateFromDistance=6):
    """
    Do thin-plate spline fixing of bad pixels. 
    This makes a few assumptions to make it fast:
    a) it uses plane of the sky distance
    b) it only uses points near the holes for interpolation,
    which isn't strictly correct, but is good enough

    invalidMask is assumed to have the semantics of:
        { False: this pixel is valid aka should be kept
        { True: this pixel is invalid aka should be interpolated

    This will definitely go bad if Z contains NaNs
    """
    # invalidMask should be primarily 0 aka primarily not invalid 

    assert((Z.shape[0] == invalidMask.shape[0]) and (Z.shape[1] == invalidMask.shape[1]))

    ZReturn = Z.copy()
    # distance to nearest invalid pixel
    dt = scipy.ndimage.distance_transform_edt(~invalidMask)

    # get a grid
    Y, X = np.meshgrid(
        np.arange(Z.shape[1]).astype(float),
        np.arange(Z.shape[0]).astype(float),
        indexing='ij')

    # fill in places with 0 distance to invalid
    toFillIn = (dt == 0) 
    # fill in from places from (within the distance but not invalid)
    toFillFrom = (dt <= interpolateFromDistance) & (dt > 0)

    # create a matrix + vector for the locations + values
    evalFromLoc = np.hstack([
        X[toFillFrom].reshape(-1,1), 
        Y[toFillFrom].reshape(-1,1)
    ])

    evalFromVal = Z[toFillFrom].reshape(-1,1)

    # set up an interpolator
    interpFunction = RBFInterpolator( evalFromLoc, evalFromVal )
    # interpolate
    toFillInValue = interpFunction(np.hstack([ X[toFillIn].reshape(-1,1), Y[toFillIn].reshape(-1,1) ]))
    # re-fill
    ZReturn[toFillIn] = toFillInValue.reshape(-1)
    return ZReturn


if __name__ == "__main__":



    args = siteDependentDefaults(parseArgs())
    args = siteDependentDefaults(args)


    alignmentConfig = {
            'registrationFits': 'nonbatchRegistrationFits/',
            'rotate90': args.rotate90
                    }


    nIn = 7 if args.model == "lostime" else 5
    nLocalFiles = 3 if args.model == "lostime" else 1

    if args.time == "":
        sys.exit("Must provide a time")

    if not os.path.exists(args.out):
        os.makedirs(args.out)



    localFiles = stageData(args)

    if args.intensityfix:
        localFilesInt = stageData(args, hmits2GongRemoteIntensity)

    if len(localFiles) != nLocalFiles:
        sys.exit("Couldn't stage the required number of files")

    toConvertGongData = fits.open(localFiles[len(localFiles)//2])
    losDemoData = padTo1024(toConvertGongData[0].data)
    metaData = getAlignedMeta(toConvertGongData, args.time, alignmentConfig)

    losToConvert = localFiles[len(localFiles)//2]
    losAuxiliary = [fn for fn in localFiles if fn != losToConvert]

    # load the data, possibly rotating, and convert to kG
    if args.rotate90:
        handleData = lambda x: x[::-1, ::-1].T 
        losDemoData = losDemoData[::-1, ::-1].T
    else:
        handleData = lambda x: x[::-1, ::-1]
        losDemoData = losDemoData[::-1, ::-1]
    losFiles = [losToConvert]+losAuxiliary
    allGongData = [padTo1024(handleData(fits.open(fn)[0].data)) for fn in losFiles]
    allGongData = np.dstack([x[:,:,None] for x in allGongData])
    if args.storedvel:
        allGongData = allGongData * 0.352
        losDemoData = losDemoData * 0.352

    if args.powernorm != 1.0:
        allGongData = np.sign(allGongData) * np.abs(allGongData) ** (1.0 / args.powernorm)

    allGongData = allGongData / 1000

    if args.blosflip:
        # sigh, some sites seem to have a different convention for blos to/from
        allGongData = -allGongData
        losDemoData = -losDemoData


    if args.intensityfix:
        
        intToConvert = localFilesInt[len(localFilesInt)//2]
        intAuxiliary = [fn for fn in localFilesInt if fn != intToConvert]
        intFiles = [intToConvert] + intAuxiliary

        intData = np.dstack([padTo1024(handleData(fits.open(fn)[0].data)) for fn in intFiles])

        limbSuppress = int(args.limbsuppress)
        diskMask = (np.hypot(metaData['cxd'], metaData['cyd']) < (metaData['gongRadiusPx'] - limbSuppress)) 
        diskMask = diskMask & (metaData['mu']>0)

        mu = metaData['mu']
        allGongDataAbs = np.abs(allGongData)
        allGongDataAbs / np.clip(mu[:,:,None], 0.001, None)
        Ip = 1.0 - np.clip(allGongDataAbs, 0, 3000) / 3000
        Ic = intData / (1.0 - 0.7*(1-mu[:,:,None]))

        ratio = Ip / Ic
        ratio = ratio / np.median(ratio[:,:,0][diskMask])
        fillIn = (ratio > 2.5) & diskMask[:,:,None]

        allGongDataFix = []
        for c in range(3):
            allGongData[:,:,c] = quickInterpolate(allGongData[:,:,c], fillIn[:,:,c])

    # stack appropriately
    allPack = torch.from_numpy(np.dstack([allGongData,
                metaData['lon'][:, :, None] / 180, metaData['lat'][:, :, None] / 90,
                metaData['mu'][:, :, None], metaData['mask'][:, :, None]
                ]))


    metaPack = np.dstack([ metaData['lon'][:, :, None] / 180, metaData['lat'][:, :, None] / 90, metaData['mu'][:, :, None], metaData['mask'][:, :, None] ])


    if args.limbsuppress:
        limbSuppress = int(args.limbsuppress)
        mask = np.hypot(metaData['cxd'], metaData['cyd']) < (metaData['gongRadiusPx'] - limbSuppress)
        allPack = allPack * mask[:, :, None]
        losDemoData = losDemoData * mask

    # permute appropriately, and send to GPU
    allPack = allPack.permute((2,0,1))[None, :, :, :].cuda()

    # set up model
    model = UNetWrapperVecHybridLattice(nIn, args.model).cuda()
    model.load_state_dict(torch.load(args.weights))
    model.eval()

    with torch.no_grad():
        # get output from model
        aLogits, nLogits, aCor, nCor, aLat, nBasis = model(allPack)

        # figure out the norm
        mostLikelyNorm = getMedianBin(nLogits)
        normUse = torch.squeeze(torch.take_along_dim(nCor, mostLikelyNorm[:, None, :, :], dim=1), dim=1)
       
        # dither the angles
        aLogits = aLogits + triangleNoiseLike(aLogits)
     
        # do the ransac-style filter
        mlAngle = torch.argmax(aLogits, dim=1)
        aLat = model.angleLattice.to(mlAngle.device)
        mlAngleMedian = latticeRANSACFilter(aLat, mlAngle, 3)
        mlAngleMedianDecode = aLat[mlAngleMedian, :]
        mlAngleDecode = aLat[mlAngle, :]

        # update it only if the predicted vector is 500G or more
        # and it changes a sign
        angle = torch.sum(mlAngleMedianDecode * mlAngleDecode, dim=3)
        update = (normUse > 0.5) & (angle < 0)
        mlAngle = torch.where(update, mlAngleMedian, mlAngle)

        # squeeze out the angles
        aCor = torch.reshape(aCor, (aCor.shape[0], aLat.shape[0], 3, aCor.shape[2], aCor.shape[3]))
        aUse = torch.squeeze(torch.take_along_dim(aCor, mlAngle[:,None,None,:,:], dim=1), dim=1)
        aUse = nn.functional.normalize(aUse, dim=1)

        # make the final prediction
        pred = aUse * normUse[:, None, :, :]

        # smooth if > 750, don't smooth < 500, trade-off in the middle
        w = torch.clamp((normUse-0.5)/0.25, 0, 1)[:, None, :, :]

        makeOdd = lambda i: i + (1-(i % 2))

        pred = w * gaussian_blur(pred, makeOdd(int(14*args.gaussianSmooth)), args.gaussianSmooth) + (1-w) * pred
        #pred = w * gaussian_blur(pred, 7, 0.5) + (1-w) * pred

        if args.renormalize:
            # optionally, renormalize the vector to the predicted norm to account for the smoothing
            pred = pred * (torch.clamp(normUse,0.0,None) / torch.linalg.norm(pred, dim=1))[:,None,:,:]


        # bring it back to the cpu, in HxWx3 shape
        pred = pred[0].permute((1,2,0)).cpu().numpy()

        if args.uct:
            angleProb = nn.functional.softmax(aLogits, dim=1)
            normProb = nn.functional.softmax(nLogits, dim=1)
            
            angleVec = torch.einsum('bkhw,kc->bchw', angleProb, aLat)
            angleUCT = 1.0 - torch.sum(angleVec**2, dim=1)**0.5
            
            normUCT = torch.sum((normUse[:,None,:,:] - nBasis[None,:,None,None])**2 * normProb, dim=1)**0.5
            normUCT = normUCT * 1000

            angleUCT = angleUCT[0].cpu().numpy()
            normUCT = normUCT[0].cpu().numpy()


        if args.compuct:
            angleProb = nn.functional.softmax(aLogits, dim=1)
            normProb = nn.functional.softmax(nLogits, dim=1)
            # K 3
            # aLat

            # K
            # nBasis

            # do each component separately
            compUCT = np.zeros((angleProb.shape[2], angleProb.shape[3], 3))
            for compi in range(3):
                # B H W, accumulate in doubles to hopefully make things more stable
                sumOfSquares = torch.zeros((angleProb.shape[2], angleProb.shape[3]), dtype=torch.double)
                sumOfSquares = sumOfSquares.to(angleProb.device)
                predc = torch.from_numpy(pred[:,:,compi]).to(aLat.device)
                # probably doable via an einop; make faster later
                for normi in range(len(nBasis)):
                    # B K H W probability of each vector
                    vecProbi = angleProb * normProb[:, normi, :, :]
                    # K each vector component -
                    vecComps = (aLat[:,compi] * nBasis[normi])[None, :, None, None] - predc
                    sumOfSquares = sumOfSquares + torch.sum(vecProbi * vecComps**2, dim=1, dtype=torch.double)

                compStd = (torch.sqrt(sumOfSquares)[0]*1000).cpu().numpy()
                compUCT[:, :, compi] = compStd
    pred = pred * 1000
    if args.powernorm != 1.0:
        pred = np.sign(pred) * np.abs(pred) ** (args.powernorm)
    
    handleMap = lambda x: depadFrom1024(x, toConvertGongData[0].data)[:,::-1]

    # visualize for comparison against Hinode
    #pred[:,:,2]  = -1 * pred[:,:,2]
  
    losByMu = losDemoData / np.clip(metaData['mu'], 0.001, None)

    outBase = os.path.join(args.out, "%s_%s" % (args.site, args.time))

    scale = lambda x: ssqrt(x)
    clip = 3000
    cm = 'PuOr'

    plt.imsave(outBase+"_blos.png", scale(handleMap(losDemoData)), vmin=-scale(clip), vmax=scale(clip), cmap=cm)
    plt.imsave(outBase+"_blosmu.png", scale(handleMap(losByMu)), vmin=-scale(clip), vmax=scale(clip), cmap=cm)
    plt.imsave(outBase+"_br.png", scale(handleMap(pred[:,:,0])), vmin=-scale(clip), vmax=scale(clip), cmap=cm)
    plt.imsave(outBase+"_bp.png", scale(handleMap(pred[:,:,1])), vmin=-scale(clip), vmax=scale(clip), cmap=cm)
    plt.imsave(outBase+"_bt.png", scale(handleMap(pred[:,:,2])), vmin=-scale(clip), vmax=scale(clip), cmap=cm)
    plt.imsave(outBase+"_b.png", brpt2c(handleMap(pred)))

    if args.uct:
        plt.imsave(outBase+"_normUCT.png", scale(handleMap(normUCT)), vmin=0, vmax=scale(clip))
        plt.imsave(outBase+"_angleUCT.png", handleMap(angleUCT), vmin=0, vmax=1)

        pred = np.dstack([pred, normUCT[:,:,None], angleUCT[:,:,None]])

    packFits(outBase+"_brpt.fits", handleMap(pred), fits.Header(), comp_level=-0.01)
    packFits(outBase+"_blosmu.fits", handleMap(losByMu), fits.Header(), comp_level=-0.01)
    packFits(outBase+"_meta.fits", handleMap(metaPack), fits.Header(), comp_level=-0.00001)


    if args.compuct:
        ext =  "rpt"
        for i in range(3):
            packFits(outBase+"_b%s.fits" % ext[i], handleMap(pred[:,:,i]), fits.Header(), comp_level=-0.01)
            packFits(outBase+"_b%s_uct.fits" % ext[i], handleMap(compUCT[:,:,i]), fits.Header(), comp_level=-0.01)


