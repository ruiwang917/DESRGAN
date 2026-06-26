import cv2
import xarray as xr
from netCDF4 import Dataset
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import warnings
from matplotlib.colors import BoundaryNorm
from mpl_toolkits.basemap import Basemap

warnings.filterwarnings("ignore")

levels = {}
levels["hour"] = [0., 0.2, 1, 5, 10, 20, 30, 40, 60, 80, 100, 150]
levels["day"] = [0., 0.2, 5, 10, 20, 30, 40, 60, 100, 150, 200, 300]
levels["week"] = [0., 0.2, 10, 20, 30, 50, 100, 150, 200, 300, 500, 1000]
levels["month"] = [0., 10, 20, 30, 40, 50, 100, 200, 300, 500, 1000, 1500]
levels["year"] = [0., 50, 100, 200, 300, 400, 600, 1000, 1500, 2000, 3000, 5000]
enum = {0: "0600", 1: "1200", 2: "1800", 3: "0000", 4: "0600"}

prcp_colours_0 = [
    "#FFFFFF",
    '#ffffd9',
    '#edf8b1',
    '#c7e9b4',
    '#7fcdbb',
    '#41b6c4',
    '#1d91c0',
    '#225ea8',
    '#253494',
    '#081d58',
    "#4B0082"]

prcp_colours = [
    "#FFFFFF",
    '#edf8b1',
    '#c7e9b4',
    '#7fcdbb',
    '#41b6c4',
    '#1d91c0',
    '#225ea8',
    '#253494',
    '#4B0082',
    "#800080",
    '#8B0000']

prcp_colormap = matplotlib.colors.ListedColormap(prcp_colours)


def read_awap_data_fc(root_dir, date_time):
    # filename = root_dir + (date_time + timedelta(1)).strftime("%Y%m%d") + ".nc"
    filename = root_dir + (date_time).strftime("%Y%m%d") + ".nc"
    data = Dataset(filename, 'r')
    #     print(data)# lat(324), lon(432)
    var = data["precip"][:]
    var = var.filled(fill_value=0)
    var = np.squeeze(var)
    data.close()
    return var


def read_awap_data_fc_get_lat_lon(root_dir, date_time):  # precip_calib_0.05_1911
    # filename=root_dir+(date_time+timedelta(1)).strftime("%Y%m%d")+".nc"
    filename = root_dir + (date_time).strftime("%Y%m%d") + ".nc"
    data = Dataset(filename, 'r')
    lats = data['lat'][:]
    lons = data['lon'][:]
    var = data["precip"][:]
    var = var.filled(fill_value=0)
    var = np.squeeze(var)
    data.close()
    return var, lats, lons


def read_access_data_calibrataion(root_dir, en, date_time, leading, var_name="pr"):
    filename = root_dir + en + "/" + date_time.strftime("%Y-%m-%d") + "_" + en + ".nc"
    data = Dataset(filename, 'r')
    var = data[var_name][leading]
    var = var.filled(fill_value=0)
    # var = cv2.resize(var, dsize=(886, 691), interpolation=cv2.INTER_CUBIC)
    data.close()
    return var


def draw_aus(var, lat, lon, domain=[112.9, 154.25, -43.7425, -9.0], level="day", titles_on=True,
             title="BARRA-R precipitation", colormap=prcp_colormap, cmap_label="Precipitation (mm)", save=False,
             path=""):
    """ basema_ploting .py
This function takes a 2D data set of a variable from BARRA and maps the data on miller projection. 
The map default span is longitude between 111E and 155E, and the span for latitudes is -45 to -30, this is SE Australia. 
The colour scale is YlGnBu at 11 levels. 
The levels specifed are suitable for annual rainfall totals for SE Australia. 
From the BARRA average netCDF, the mean prcp should be multiplied by 24*365
"""


    fig = plt.figure()
    level = levels[level]
    map = Basemap(projection="mill", llcrnrlon=domain[0], llcrnrlat=domain[2], urcrnrlon=domain[1], urcrnrlat=domain[3],
                  resolution='l')
    map.drawcoastlines()
    #     map.drawmapboundary()
    #     map.drawparallels(np.arange(-90., 120., 5.),labels=[1,0,0,0])
    #     map.drawmeridians(np.arange(-180.,180., 5.),labels=[0,0,0,1])
    llons, llats = np.meshgrid(lon, lat)  # 将维度按照 x,y 横向竖向
    x, y = map(llons, llats)

    norm = BoundaryNorm(level, len(level) - 1)
    data = xr.DataArray(var, coords=[lat, lon], dims=["lat", "lon"])
    cs = map.pcolormesh(x, y, data, norm=norm, cmap=colormap)

    if titles_on:
        # label with title, latitude, longitude, and colormap
        plt.title(title)
        plt.xlabel("\n\nLongitude")
        plt.ylabel("Latitude\n\n")
        cbar = plt.colorbar(ticks=level[:-1], shrink=0.8, extend="max")
        cbar.ax.set_ylabel(cmap_label)
        cbar.ax.set_xticklabels(level)
    if save:
        plt.savefig(path)
    else:
        plt.show()
    plt.cla()
    plt.close("all")
    return
