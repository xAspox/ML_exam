import cv2, os, argparse, random
import numpy as np
from google.colab.patches import cv2_imshow


def init_parameter():   
    parser = argparse.ArgumentParser(description='Test')
    parser.add_argument("--videos", type=str, default='foo_videos/', help="Dataset folder")
    parser.add_argument("--results", type=str, default='foo_results/', help="Results folder")
    args = parser.parse_args()
    return args

args = init_parameter()

# Here you should initialize your method
from fire_detector import FireDetector
from fire_classifier import FireClassifier
path = 'weights.pth'
model = FireClassifier()  # carica il modello della rete 
net = FireDetector(model, path)

################################################

# For all the test videos
for video in os.listdir(args.videos):
    
    print('START')
    print(video)
    # Process the video
    ret = True
    cap = cv2.VideoCapture('foo_videos/'+video)
    # print(cap)
    ret, img = cap.read()

    frames = []
    num_frames = 5 # numero di frame processati dal modello
    fps = 30 #numero di frame contenuti in un secondo del video
    frame_rate = 10 # numero di frame prelevati al secondo

    sample_frame = fps/frame_rate # numero che ci dice ogni quanto campionare
    i = 0
    while ret:

        if i % sample_frame == 0:
            frames.append(img)


        ret, img = cap.read()
        # Here you should add your code for applying your method
        if len(frames) == num_frames:
            net.detect_fire(frames)
            frames.clear()
        

        i = (i + 1) % sample_frame
        ########################################################

    cap.release()
    print(net.list)
    f = open(args.results+video+".txt", "w")

    # Here you should add your code for writing the results

    pos_neg, t = net.final_results(fps=fps, consecutive_frames=3, num_frames=num_frames, sample_frame=sample_frame)
    
    print('pos='+str(pos_neg)+' t='+str(t))
    if pos_neg:
        print(t)
        f.write(str(t))
    ########################################################
    f.close()
    