import cv2
import os 
import mediapipe as mp
import numpy as np 
import glob
from tqdm import tqdm

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

def convert_to_yolo_format(x_min, y_min, x_max, y_max, image_width, image_height):
    # 중심 좌표 계산
    center_x = (x_min + x_max) / 2.0
    center_y = (y_min + y_max) / 2.0
    
    # 너비 및 높이 계산
    bbox_width = x_max - x_min
    bbox_height = y_max - y_min
    
    # 정규화
    center_x /= image_width
    center_y /= image_height
    bbox_width /= image_width
    bbox_height /= image_height
    
    return center_x, center_y, bbox_width, bbox_height

def save_yolo_format_to_txt(filename, x_center, y_center, width, height,keypoints):

    with open(filename, 'w') as file:
        file.write(f"0 {x_center} {y_center} {width} {height} ")  # Assuming class id 0
        for i in keypoints:
            file.write(f"{i[0]} {i[1]} {i[2]} ")
        file.write("\n")
def read_txt(pth):
    with open(pth,'r') as f:
        d = f.readline().split(" ")
    return d

if __name__ == "__main__":
    print('main')
    crop_path = "M:/personalProject/merihand/datasets/hand_datasets_21key_add/crop_images"
    crop_image_path = "M:/personalProject/merihand/datasets/hand_datasets_21key_add/images"

    crop_labels_path = "M:/personalProject/merihand/datasets/hand_datasets_21key_add/labels"

    ims_pth = "M:/personalProject/merihand/datasets/hand_datasets/images/train/"
    labels_pth = "M:/personalProject/merihand/datasets/hand_datasets/labels/train"

    for im in tqdm(os.listdir(ims_pth)):


        bn = os.path.basename(im)
        bn_label = bn.replace(".jpg",".txt")
        im_label = os.path.join(labels_pth,bn_label)

        d = read_txt(im_label)
        
        yolo_keypoints = list(map(float,d[5:]))
        yolo_keypoints = np.array(yolo_keypoints).reshape(-1,3)
        obj_class = int(d[0])
        img = cv2.imread(os.path.join(ims_pth, im))  # 이미지 경로 수정
        image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        height,width,_=img.shape

        results = hands.process(image_rgb)
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks: 
                # 손의 경계 계산
                x_min_o = min([lm.x for lm in hand_landmarks.landmark])
                y_min_o = min([lm.y for lm in hand_landmarks.landmark])
                x_max_o = max([lm.x for lm in hand_landmarks.landmark])
                y_max_o = max([lm.y for lm in hand_landmarks.landmark])
                
                x_min = int(x_min_o * width) 
                y_min = int(y_min_o * height) 
                x_max = int(x_max_o * width) 
                y_max = int(y_max_o * height) 
                
                img_x_min = int(max(x_min - 200, 0))
                img_y_min = int(max(y_min - 200, 0))
                img_x_max = int(min(x_max + 200, width))
                img_y_max = int(min(y_max + 200, height))
                
                cropped_image = img[img_y_min:img_y_max, img_x_min:img_x_max]
                cropped_width, cropped_height = img_x_max - img_x_min, img_y_max - img_y_min

            cv2.imwrite(os.path.join(crop_image_path,bn),cropped_image)
            # keypoint 
            adjusted_keypoints = []
            label_keypoints = [] 
            for kp in yolo_keypoints:
                kp_x = kp[0] * width
                kp_y = kp[1] * height
                # print(kp_x,kp_y)

                # 크롭된 이미지 내에서의 상대적 좌표로 변환
                adj_x = kp_x - img_x_min
                adj_y = kp_y - img_y_min

                if 0 <= adj_x < x_max and 0 <= adj_y < y_max:
                    adjusted_keypoints.append([int(adj_x), int(adj_y), kp[2]])
                    label_keypoints.append([(adj_x/cropped_width),(adj_y/cropped_height),kp[2]])

            # Bbox 
            # print(adjusted_keypoints)
            box_x_min = int((x_min - img_x_min) / (img_x_max - img_x_min) * cropped_width-50)
            box_y_min = int((y_min - img_y_min) / (img_y_max - img_y_min) * cropped_height-50)
            box_x_max = int((x_max - img_x_min) / (img_x_max - img_x_min) * cropped_width+50)
            box_y_max = int((y_max - img_y_min) / (img_y_max - img_y_min) * cropped_height+50)

            x_center,y_center,bbox_width,bbox_height = convert_to_yolo_format(
                box_x_min,box_y_min,box_x_max,box_y_max,cropped_width,cropped_height
            )
            # label 저장 
            save_yolo_format_to_txt(os.path.join(crop_labels_path,bn_label),x_center,y_center,
                                    bbox_width,bbox_height,label_keypoints)
            # # 확인용 
            # for kp in adjusted_keypoints:
            #     cv2.circle(cropped_image, (kp[0], kp[1]), 2, (0, 255, 0), -1)
            # cv2.rectangle(cropped_image,(box_x_min,box_y_min),(box_x_max,box_y_max),(0,255,255),2)
        else:
            print(f"Hands not detecting : {bn}")
         # 메모리에서 이미지 해제
        img = None
        cropped_image = None