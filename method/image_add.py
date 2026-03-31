import os 
import glob 
import cv2
import numpy as np 
import mediapipe as mp 
from scipy.ndimage import maximum_filter, label, find_objects

# Initialize MediaPipe hands and drawing utils
mphands = mp.solutions.hands
hands = mphands.Hands()
mp_drawing = mp.solutions.drawing_utils

colors = [
    (255, 0, 0),      # 파란색
    (0, 255, 0),      # 초록색
    (0, 0, 255),      # 빨간색
    (255, 255, 0),    # 하늘색
    (255, 0, 255),    # 자홍색
    (0, 255, 255),    # 노란색
    (128, 0, 128),    # 보라색
    (0, 128, 128),    # 청록색
    (128, 128, 0),    # 올리브색
    (128, 0, 0),      # 밤색
    (0, 128, 0),      # 녹색
    (0, 0, 128),      # 네이비
    (100, 192, 0),  # 은색
    (128, 128, 128),  # 회색
    (255, 165, 0),    # 주황색
    (255, 20, 147),   # 핫핑크
    (75, 0, 130),     # 인디고
    (173, 216, 230),  # 연한 하늘색
    (255, 105, 180),  # 핑크
    (255, 69, 0),     # 오렌지레드
    (154, 205, 50),   # 황록색
    (186, 85, 211)    # 중간 보라색
]

def detect_skin(image):
    ycrcb= cv2.cvtColor(image,cv2.COLOR_BGR2YCrCb)
    lower_skin = np.array([60,50,30],dtype=np.uint8)
    upper_skin = np.array([200,180,105],dtype=np.uint8)

    skin_mask = cv2.inRange(ycrcb,lower_skin,upper_skin)

    return skin_mask

def segment_hand_and_arm(image):
    skin_mask = detect_skin(image)
    contours,_ = cv2.findContours(skin_mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours,key=cv2.contourArea)
        mask = np.zeros_like(skin_mask)
        cv2.drawContours(mask,[largest_contour],-1,255,thickness=cv2.FILLED)
        return mask, largest_contour
    else:
        return skin_mask,None
    
def apply_mask(image,mask):
    result = cv2.bitwise_and(image,image,mask=mask)
    background = cv2.bitwise_not(mask)
    result[background==255] = 0 
    return result 

def find_local_maxima(dist_transform):
    neighborhood_size = 130 
    local_max = maximum_filter(dist_transform,neighborhood_size) == dist_transform
    labeled, num_objects = label(local_max)

    slices = find_objects(labeled)
    coordinates = [] 
    for dy,dx in slices:
        x_center = (dx.start + dx.stop -1)//2
        y_center = (dy.start + dy.stop -1)//2 
        coordinates.append((x_center,y_center))

    return coordinates 

def remove_points_in_bounding_box_and_margin(points,x_min,y_min,x_max,y_max,margin):
    filtered_points = [] 
    for pt in points:
        x,y = pt 
        if not (x_min-margin <= x <= x_max + margin and y_min-margin <= y <= y_max+margin):
            filtered_points.append(pt)

    return filtered_points

def distance_to_edges(point, image_width, image_height):
    x, y = point
    
    # 좌, 우, 상, 하 가장자리까지의 거리 계산
    distance_left = x
    distance_right = image_width - x
    distance_top = y
    distance_bottom = image_height - y
    
    # 가장 가까운 가장자리까지의 거리 반환
    return min(distance_left, distance_right, distance_top, distance_bottom)

def find_closest_point_to_edge(points, image_width, image_height):
    # 각 점과 이미지 경계까지의 최소 거리 계산
    min_distance = float('inf')
    closest_point = None

    for point in points:
        distance = distance_to_edges(point, image_width, image_height)
        if distance < min_distance:
            min_distance = distance
            closest_point = point

    return closest_point

