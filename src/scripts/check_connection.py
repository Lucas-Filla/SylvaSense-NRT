"""Quick check that Earth Engine works.  Run:  python -m src.scripts.check_connection"""
import ee

from src.data_pipeline import init_ee


def verify_connection():
    print('\nInitializing link...')

    try:
        init_ee()
        #Porto Velho, Brazil
        test_point = ee.Geometry.Point([-63.90, -8.76]) #longitude, latitude (I didn't know it was supposed to be switched at first which led to some issues)
        #COPERNICUS/S2: Accessing the Sentinel-2 Satellites
        #SR: Surface Reflectance - Means that the data has been preprocessed to remove the haze in the atmosphere
        #HARMONIZED: Harmonizes the images from the satellite so the model doesn't get confused
        image = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED") \
            .filterBounds(test_point) \
            .sort('system:time_start', False) \
            .first()

        print("\nConnection Successful!")
        print("Satellite: Sentinel-2")
        print(f"Image ID: {image.get('system:index').getInfo()}")
        print(f"Capture Date: {image.date().format('YYYY-MM-dd').getInfo()}")
        print(f"Cloud Cover: {image.get('CLOUDY_PIXEL_PERCENTAGE').getInfo()}")
        print("\n We are officially connected with the Sentinel Constellation!\n")

    except Exception as e:
        print("\nConnection Failed :(")
        print(f"Error: {e}")
        print("\n Make sure you ran 'earthengine authenticate' and set EE_PROJECT_ID in .env\n")


if __name__ == "__main__":
    verify_connection()
