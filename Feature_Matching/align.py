import numpy as np
import cv2
import os
import argparse

def split_helper(img: np.ndarray):
    """
    Splits the image into three equal parts and returns the three parts.

    Args:
    - img: 2D array representing the image.

    Returns:
    - B: 2D array representing the top third of the image.
    - G: 2D array representing the middle third of the image.
    - R: 2D array representing the bottom third of the image.
    """

    assert (len(img.shape)==2)

    # Split the image into three equal parts
    total_height = img.shape[0]
    each_image_height = int(total_height/3)
    
    B = img[:each_image_height]
    G = img[each_image_height: 2*each_image_height]
    R = img[2*each_image_height:-1]

    return B, G, R

def align_images(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Aligns the provided RGB channels of an image based on feature-based image registration.
    
    Args:
    - r: 2D array representing the Red channel of the image.
    - g: 2D array representing the Green channel of the image (reference channel).
    - b: 2D array representing the Blue channel of the image.

    Returns:
    - aligned_image: 3D array representing the aligned RGB image.

    Workflow:
    1. Feature Detection and Matching:
        a. Detect keypoints and compute the descriptors using the provided feature detector (ORB).
        b. Match the descriptors between the channel and the reference channel g.
        c. Sort the matches based on match quality/distance.

    2. Estimate Transformation:
        a. Estimate the transformation (e.g., translation, rotation) that aligns the detected keypoints between the channel and the reference channel g.
           Use a method such as RANSAC for robust estimation.

    3. Apply Transformation:
        a. Use the obtained transformation matrix to warp the channels r and b to align them with the reference channel g.

    4. Merge Channels:
        a. Combine the aligned r, g, and b channels to create the resultant aligned RGB image.
    """

    assert (r.shape == g.shape == b.shape)

    # Initialize ORB detector
    orb = cv2.ORB_create()
    
    kp_b = orb.detect(b,None)
    kp_b, des_b = orb.compute(b, kp_b)
    
    kp_g = orb.detect(g,None)
    kp_g, des_g = orb.compute(g, kp_g)
    
    kp_r = orb.detect(r,None)
    kp_r, des_r = orb.compute(r, kp_r)
    
    des_r = des_r.astype(np.float32)
    des_g = des_g.astype(np.float32)
    des_b = des_b.astype(np.float32)


    # Matcher
    def matcher(des_query, des_trainer):
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
        search_params = dict(checks=50)   # or pass empty dictionary
    
        flann = cv2.FlannBasedMatcher(index_params,search_params)
        
        matches = flann.knnMatch(des_query,des_trainer,k=2)
 
        good_matches = []
        
        # ratio test as per Lowe's paper
        for i,(m,n) in enumerate(matches):
            if m.distance < 0.75*n.distance:
                good_matches.append(m)
        
        return good_matches
    
    matches_r = matcher(des_r, des_g)
    matches_b = matcher(des_b, des_g)
    
    
    def align_channel(matches, query_image, trainer_image, kp_q, kp_t):
        MIN_MATCH_COUNT = 10

        if len(matches) > MIN_MATCH_COUNT:
            query_pts = np.float32([ kp_q[m.queryIdx].pt for m in matches ]).reshape(-1,1,2)
            trainer_pts = np.float32([ kp_t[m.trainIdx].pt for m in matches ]).reshape(-1,1,2)
        
            M, _ = cv2.findHomography(query_pts, trainer_pts, cv2.RANSAC,5.0)
            h,w = trainer_image.shape
            warped_query = cv2.warpPerspective(query_image, M, (w, h))
            
            return warped_query
        else:
            raise ValueError(f"Not enough matches are found - {len(matches)}/{MIN_MATCH_COUNT}")



    # Use green channel as reference and align
    r_transform = align_channel(matches_r, r, g, kp_r, kp_g)
    b_transform = align_channel(matches_b, b, g, kp_b, kp_g)


    # Merge the channels
    
    #aligned_img = np.dstack((r_transform,g,b_transform))
    aligned_img = np.dstack((b_transform,g,r_transform))

    assert (aligned_img.shape == (g.shape[0], g.shape[1], 3) == (r_transform.shape[0], r_transform.shape[1], 3) == (b_transform.shape[0], b_transform.shape[1], 3))
    

    # Return aligned image

    return aligned_img


if __name__ == '__main__':
    """
    Feel free to test your function here.
    """
    parser = argparse.ArgumentParser(description="Get Source and Destination")
    parser.add_argument("--input", type=str, required=True, help="Input folder with images")
    parser.add_argument("--output", type=str, required=True, help="Output folder for results")
    args = parser.parse_args()
    
    for filename in os.listdir(args.input):
        input_file_path = os.path.join(args.input, filename)
        image = cv2.imread(input_file_path, cv2.IMREAD_GRAYSCALE)
    
        B, G, R = split_helper(image)
        aligned_img = align_images(R, G, B)
        
        output_filename = filename.split('_')[0]+'_aligned_'+filename.split('_')[2]
        save_path = os.path.join(args.output, output_filename)
        cv2.imwrite(save_path, aligned_img)