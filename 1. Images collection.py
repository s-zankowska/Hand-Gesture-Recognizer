import cv2
import os

# define values
n = 100 # number of frames to be collected from each person for each class
K = 36 # number of classes (letters + digits)
p = 10 # number of people collecting the data

def create_folder(class_):
    try:
        # create a folder for the data
        if not os.path.exists('data' + str(class_)):
            os.makedirs('data' + str(class_))

    # if not created then raise error
    except OSError:
        print('Error: Creating directory of data')


def collect_data(class_, no_frames, p_index):
    # read the video from specified path (front laptop camera)
    cam = cv2.VideoCapture(0)
    currentframe = 0    #describes th number of frame in one go
    total_frames = (p_index - 1)*no_frames  #describes total number of frames in the folder for a given class
    #(p_index is the order of the person and no_frames is how many frames we take in each go)

    while True:
        ret, frame = cam.read()

        # display the captured frame with the text indicating which letter should be shown
        text = 'Sign:'+str(class_)
        cv2.putText(frame, text, (100, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3,
                    cv2.LINE_AA)
        cv2.imshow('Camera', frame)

        # press 's' to start
        if cv2.waitKey(1) == ord('s'):
            break

    while currentframe < no_frames:
        cv2.waitKey(50)
        ret, frame = cam.read()
        cv2.imshow('Camera', frame)

        name = './data' + str(class_) + '/frame' + str(total_frames) + '.jpg'
        print('Creating...' + name)

        # writing the extracted images
        cv2.imwrite(name, frame)

        # increase counter
        currentframe += 1
        total_frames += 1

    # Release all space and windows once done
    cam.release()
    cv2.destroyAllWindows()

classes = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I',
           'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R',
           'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

#automatic
def collect_auto(num_frames, p_index):
    for cat in classes:
        create_folder(cat)
        collect_data(cat, num_frames, p_index)

#choose specific class one by one
def collect_manual(num_frames, p_index, cat):
    create_folder(cat)
    collect_data(cat, num_frames, p_index)

collect_auto(200, 2)