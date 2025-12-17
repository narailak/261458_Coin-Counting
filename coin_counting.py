import cv2
import numpy as np

def coinCounting(filename):
    im = cv2.imread(filename)
    if im is None:
        return [0, 0]
    
    target_size = (int(im.shape[1]/2), int(im.shape[0]/2))
    im = cv2.resize(im, target_size)
    
    # CLAHE for lighting correction
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    im_clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    im_blurred = cv2.GaussianBlur(im_clahe, (3, 3), 0)
    hsv = cv2.cvtColor(im_blurred, cv2.COLOR_BGR2HSV)
    
    # Yellow coin detection
    mask_yellow = cv2.inRange(hsv, (24, 20, 130), (35, 255, 255))
    mask_yellow = cv2.medianBlur(mask_yellow, 5)
    
    kernel4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    kernel5 = np.ones((1, 7), np.uint8)
    
    mask_yellow = cv2.morphologyEx(mask_yellow, cv2.MORPH_ERODE, kernel4)
    mask_yellow = cv2.morphologyEx(mask_yellow, cv2.MORPH_ERODE, kernel5)
    
    # Blue coin detection
    mask_blue = cv2.inRange(hsv, (92, 45, 100), (140, 255, 255))
    mask_blue2 = cv2.inRange(hsv, (92, 10, 220), (120, 200, 255))
    mask_blue2 = cv2.medianBlur(mask_blue2, 5)
    
    mask_blue2 = cv2.morphologyEx(mask_blue2, cv2.MORPH_DILATE, 
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10)))
    mask_blue2 = cv2.morphologyEx(mask_blue2, cv2.MORPH_CLOSE, 
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20)))
    
    mask_blue = cv2.bitwise_or(mask_blue, mask_blue2)
    mask_blue = cv2.medianBlur(mask_blue, 5)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    kernel2 = np.ones((3, 3), np.uint8)
    kernel3 = np.ones((1, 4), np.uint8)
    
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_ERODE, kernel)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel2)
    mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel3)
    
    # Watershed algorithm for counting
    def count_coins_watershed(mask):
        dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        ret, sure_fg = cv2.threshold(dist_transform, 0.4 * dist_transform.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        
        kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        sure_bg = cv2.dilate(mask, kernel_dilate, iterations=3)
        unknown = cv2.subtract(sure_bg, sure_fg)
        
        ret, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        
        img_for_watershed = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(img_for_watershed, markers)
        
        num_coins = len(np.unique(markers)) - 2
        return num_coins
    
    yellow = count_coins_watershed(mask_yellow)
    blue = count_coins_watershed(mask_blue)
    
    return [yellow, blue]


if __name__ == "__main__":
    for i in range(1, 11):
        print(i, ":", coinCounting('./CoinCounting/coin' + str(i) + '.jpg'))