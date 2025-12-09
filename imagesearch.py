import pyautogui as pag
import time
import os
import tkinter
import move
from PIL import ImageGrab, Image
import numpy as np
import loadsettings
import imagehash
from scipy import ndimage
from scipy.signal import correlate2d

class TemplateTooLargeError(Exception):
    def __init__(self, template_size, image_size):
        self.template_size = template_size
        self.image_size = image_size
        super().__init__(f"Template size {template_size} is larger than image size {image_size}")

def _normalized_cross_correlation(template, image):
    """
    Compute normalized cross-correlation between template and image.
    Returns correlation map similar to cv2.matchTemplate with TM_CCOEFF_NORMED.
    """
    # Convert to grayscale if needed
    if len(template.shape) == 3:
        template = np.mean(template, axis=2)
    if len(image.shape) == 3:
        image = np.mean(image, axis=2)
    
    # Normalize template
    template = template.astype(np.float32)
    template = template - np.mean(template)
    template_norm = np.sqrt(np.sum(template ** 2))
    if template_norm == 0:
        return np.zeros((image.shape[0] - template.shape[0] + 1, 
                        image.shape[1] - template.shape[1] + 1))
    template = template / template_norm
    
    # Compute correlation
    result = correlate2d(image.astype(np.float32), template, mode='valid')
    
    # Normalize by local image variance
    image_sq = image.astype(np.float32) ** 2
    local_sum = correlate2d(image.astype(np.float32), np.ones(template.shape), mode='valid')
    local_sum_sq = correlate2d(image_sq, np.ones(template.shape), mode='valid')
    local_mean = local_sum / (template.shape[0] * template.shape[1])
    local_var = local_sum_sq / (template.shape[0] * template.shape[1]) - local_mean ** 2
    local_std = np.sqrt(local_var)
    
    # Avoid division by zero
    local_std[local_std < 1e-8] = 1e-8
    result = result / (local_std * template_norm)
    
    return result

def templateMatch(smallImg, bigImg):
    """
    Template matching using normalized cross-correlation.
    Returns (min_val, max_val, min_loc, max_loc) similar to cv2.minMaxLoc.
    """
    if isinstance(smallImg, np.ndarray):
        template = smallImg
    else:
        template = np.array(smallImg)
    
    if isinstance(bigImg, np.ndarray):
        image = bigImg
    else:
        image = np.array(bigImg)
    
    if template.shape[0] > image.shape[0] or template.shape[1] > image.shape[1]:
        raise TemplateTooLargeError(
            template_size=(template.shape[1], template.shape[0]),  # (width, height)
            image_size=(image.shape[1], image.shape[0])          # (width, height)
        )
    
    # Handle different image formats
    if len(template.shape) == 3 and template.shape[2] == 4:
        template = template[:, :, :3]  # Remove alpha channel
    if len(image.shape) == 3 and image.shape[2] == 4:
        image = image[:, :, :3]  # Remove alpha channel
    
    # Convert BGR to RGB if needed (PIL uses RGB)
    if len(template.shape) == 3:
        template = template[:, :, ::-1]  # BGR to RGB
    if len(image.shape) == 3:
        image = image[:, :, ::-1]  # BGR to RGB
    
    result = _normalized_cross_correlation(template, image)
    
    # Find min and max locations
    min_val = np.min(result)
    max_val = np.max(result)
    min_loc = np.unravel_index(np.argmin(result), result.shape)
    max_loc = np.unravel_index(np.argmax(result), result.shape)
    
    # Convert to (x, y) format (column, row)
    min_loc = (min_loc[1], min_loc[0])
    max_loc = (max_loc[1], max_loc[0])
    
    return (min_val, max_val, min_loc, max_loc)

def _screenshot_region(x, y, w, h):
    """Take a screenshot of a specific region using PIL ImageGrab."""
    # ImageGrab.grab() takes bbox as (left, top, right, bottom)
    bbox = (x, y, x + w, y + h)
    return ImageGrab.grab(bbox=bbox)

def _screenshot_region_np(x, y, w, h):
    """Take a screenshot and return as numpy array."""
    img = _screenshot_region(x, y, w, h)
    return np.array(img)

def locateImageOnScreen(target, x, y, w, h, threshold=0):
    """Locate an image on screen using template matching."""
    screen = _screenshot_region(x, y, w, h)
    screen_np = np.array(screen)
    
    # Convert target to numpy if it's a PIL Image
    if not isinstance(target, np.ndarray):
        target_np = np.array(target)
    else:
        target_np = target
    
    # Ensure RGB format
    if len(screen_np.shape) == 3 and screen_np.shape[2] == 4:
        screen_np = screen_np[:, :, :3]
    if len(target_np.shape) == 3 and target_np.shape[2] == 4:
        target_np = target_np[:, :, :3]
    
    _, max_val, _, max_loc = templateMatch(target_np, screen_np)
    if max_val < threshold:
        return None
    return (max_val, max_loc)

def locateTransparentImage(target, screen, threshold):
    """Locate transparent image by converting to grayscale."""
    # Convert to numpy if needed
    if not isinstance(screen, np.ndarray):
        screen_np = np.array(screen)
    else:
        screen_np = screen
    
    if not isinstance(target, np.ndarray):
        target_np = np.array(target)
    else:
        target_np = target
    
    # Convert to grayscale
    if len(screen_np.shape) == 3:
        if screen_np.shape[2] == 4:  # RGBA
            screen_gray = np.dot(screen_np[:, :, :3], [0.299, 0.587, 0.114])
        else:  # RGB
            screen_gray = np.dot(screen_np, [0.299, 0.587, 0.114])
    else:
        screen_gray = screen_np
    
    if len(target_np.shape) == 3:
        if target_np.shape[2] == 4:  # RGBA
            target_gray = np.dot(target_np[:, :, :3], [0.299, 0.587, 0.114])
        else:  # RGB
            target_gray = np.dot(target_np, [0.299, 0.587, 0.114])
    else:
        target_gray = target_np
    
    _, max_val, _, max_loc = templateMatch(target_gray, screen_gray)
    if max_val < threshold:
        return None
    return (max_val, max_loc)

def locateTransparentImageOnScreen(target, x, y, w, h, threshold=0):
    """Locate transparent image on screen."""
    screen = _screenshot_region_np(x, y, w, h)
    return locateTransparentImage(target, screen, threshold)

def similarHashes(hash1, hash2, threshold):
    """Check if two image hashes are similar."""
    return hash1 - hash2 < threshold

def locateImageWithMaskOnScreen(image, mask, x, y, w, h, threshold=0):
    """Locate image with mask using masked template matching."""
    screen = _screenshot_region_np(x, y, w, h)
    
    # Convert to numpy if needed
    if not isinstance(screen, np.ndarray):
        screen_np = np.array(screen)
    else:
        screen_np = screen
    
    if not isinstance(image, np.ndarray):
        image_np = np.array(image)
    else:
        image_np = image
    
    if not isinstance(mask, np.ndarray):
        mask_np = np.array(mask)
    else:
        mask_np = mask
    
    # Handle alpha channels
    if len(screen_np.shape) == 3 and screen_np.shape[2] == 4:
        screen_np = screen_np[:, :, :3]
    if len(image_np.shape) == 3 and image_np.shape[2] == 4:
        image_np = image_np[:, :, :3]
    
    # Ensure mask is 2D
    if len(mask_np.shape) == 3:
        mask_np = np.mean(mask_np, axis=2)
    
    # Normalize mask to 0-1 range
    if mask_np.max() > 1:
        mask_np = mask_np.astype(np.float32) / 255.0
    
    # Apply mask to template
    if len(image_np.shape) == 3:
        masked_template = image_np * mask_np[:, :, np.newaxis]
    else:
        masked_template = image_np * mask_np
    
    # Compute correlation with mask
    result = _normalized_cross_correlation(masked_template, screen_np)
    
    # Apply mask weighting
    mask_sum = np.sum(mask_np)
    if mask_sum > 0:
        result = result * (mask_np.shape[0] * mask_np.shape[1] / mask_sum)
    
    max_val = np.max(result)
    max_loc = np.unravel_index(np.argmax(result), result.shape)
    max_loc = (max_loc[1], max_loc[0])  # Convert to (x, y)
    
    if max_val < threshold:
        return None
    return (max_val, max_loc)

def _find_contours(binary_mask):
    """Find contours in a binary mask using scipy."""
    from scipy import ndimage
    
    # Label connected components
    labeled, num_features = ndimage.label(binary_mask)
    
    if num_features == 0:
        return []
    
    contours = []
    for i in range(1, num_features + 1):
        component = (labeled == i)
        coords = np.argwhere(component)
        if len(coords) > 0:
            y_min, x_min = coords.min(axis=0)
            y_max, x_max = coords.max(axis=0)
            contours.append({
                'coords': coords,
                'bbox': (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1),
                'area': np.sum(component)
            })
    
    return contours

def findColorObjectHSL(img, hslRange, kernel=None, mode="point", best=1, draw=False):
    """
    Find objects of a specific color in the HSL range.
    
    Args:
        img (numpy.ndarray): Input image in RGB format (PIL uses RGB).
        hslRange (list): HSL range [(H_min, S_min, L_min), (H_max, S_max, L_max)].
        kernel (numpy.ndarray): Kernel for erosion (optional).
        mode (str): "point" to return center of bounding box, "box" to return bounding boxes.
        best (int): Number of top contours to return (default 1).
        draw (bool): Whether to draw bounding boxes on the image.
    
    Returns:
        tuple or list: Coordinates of the center or bounding boxes.
    """
    # Convert to numpy if needed
    if not isinstance(img, np.ndarray):
        img_np = np.array(img)
    else:
        img_np = img.copy()
    
    # Ensure RGB format
    if len(img_np.shape) == 3 and img_np.shape[2] == 4:
        img_np = img_np[:, :, :3]
    
    # Convert RGB to HSL
    img_rgb = img_np.astype(np.float32) / 255.0
    
    r, g, b = img_rgb[:, :, 0], img_rgb[:, :, 1], img_rgb[:, :, 2]
    max_val = np.maximum(np.maximum(r, g), b)
    min_val = np.minimum(np.minimum(r, g), b)
    delta = max_val - min_val
    
    # Lightness
    l = (max_val + min_val) / 2.0
    
    # Saturation
    s = np.zeros_like(l)
    mask = delta != 0
    s[mask] = delta[mask] / (1 - np.abs(2 * l[mask] - 1))
    
    # Hue
    h = np.zeros_like(l)
    mask_r = (max_val == r) & (delta != 0)
    mask_g = (max_val == g) & (delta != 0)
    mask_b = (max_val == b) & (delta != 0)
    
    h[mask_r] = 60 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6)
    h[mask_g] = 60 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2)
    h[mask_b] = 60 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4)
    
    # Normalize HSL values
    h = h / 360.0 * 100.0  # H: 0-100
    s = s * 100.0  # S: 0-100
    l = l * 100.0  # L: 0-100
    
    # Create binary mask
    hLow, sLow, lLow = hslRange[0]
    hHigh, sHigh, lHigh = hslRange[1]
    
    binary_mask = ((h >= hLow) & (h <= hHigh) &
                   (s >= sLow) & (s <= sHigh) &
                   (l >= lLow) & (l <= lHigh)).astype(np.uint8) * 255
    
    # Apply erosion if kernel provided
    if kernel is not None:
        binary_mask = ndimage.binary_erosion(binary_mask, kernel).astype(np.uint8) * 255
    
    # Find contours
    contours = _find_contours(binary_mask)
    
    if not contours:
        return None
    
    # Sort by area
    contours = sorted(contours, key=lambda c: c['area'], reverse=True)[:best]
    
    results = []
    for contour in contours:
        x, y, w, h = contour['bbox']
        results.append((x + w // 2, y + h // 2) if mode == "point" else (x, y, w, h))
        if draw:
            # Draw rectangle on image
            img_np[y:y+h, x:x+w, :] = [0, 255, 0]  # Green rectangle
    
    if draw:
        img_pil = Image.fromarray(img_np)
        filename = f"{time.time()}.png"
        img_pil.save(filename)
        print(f"Saved debug image to {filename}")
    
    return results if best > 1 else results[0]

def findColorObjectRGB(img, rgbTarget, variance=0, kernel=None, mode="point", best=1, draw=False):
    """
    Quickly find objects of a specific color in the RGB range with variance.
    
    Args:
        img (numpy.ndarray): Input image in RGB format (PIL uses RGB).
        rgbTarget (tuple): Target RGB color (R, G, B), values 0-255.
        variance (int): Allowed variation (0-255) for each color component.
        kernel (numpy.ndarray): Kernel for erosion (optional).
        mode (str): "point" to return center of bounding box, "box" to return bounding boxes.
        best (int): Number of top contours to return (default 1).
        draw (bool): Whether to draw bounding boxes on the image.
    
    Returns:
        tuple or list: Coordinates of the center or bounding boxes.
    """
    # Convert to numpy if needed
    if not isinstance(img, np.ndarray):
        img_np = np.array(img)
    else:
        img_np = img.copy()
    
    # Ensure RGB format
    if len(img_np.shape) == 3 and img_np.shape[2] == 4:
        img_np = img_np[:, :, :3]
    
    # Compute lower and upper bounds
    lower_bound = np.clip(np.array(rgbTarget) - variance, 0, 255).astype(np.uint8)
    upper_bound = np.clip(np.array(rgbTarget) + variance, 0, 255).astype(np.uint8)
    
    # Create binary mask
    binary_mask = ((img_np[:, :, 0] >= lower_bound[0]) & (img_np[:, :, 0] <= upper_bound[0]) &
                   (img_np[:, :, 1] >= lower_bound[1]) & (img_np[:, :, 1] <= upper_bound[1]) &
                   (img_np[:, :, 2] >= lower_bound[2]) & (img_np[:, :, 2] <= upper_bound[2])).astype(np.uint8) * 255
    
    # Apply erosion if kernel provided
    if kernel is not None:
        binary_mask = ndimage.binary_erosion(binary_mask, kernel).astype(np.uint8) * 255
    
    # Find contours
    contours = _find_contours(binary_mask)
    
    if not contours:
        return None
    
    # Sort by area
    contours = sorted(contours, key=lambda c: c['area'], reverse=True)[:best]
    
    results = []
    for contour in contours:
        x, y, w, h = contour['bbox']
        results.append((x + w // 2, y + h // 2) if mode == "point" else (x, y, w, h))
        if draw:
            # Draw rectangle on image (red rectangle)
            img_np[y:y+h, x:x+w, :] = [255, 0, 0]
    
    if draw:
        img_pil = Image.fromarray(img_np)
        filename = f"{time.time()}.png"
        img_pil.save(filename)
        print(f"Saved debug image to {filename}")
    
    return results if best > 1 else results[0]

def fastFeatureMatching(haystack, needle):
    """
    Simplified feature matching using template matching.
    Note: Full ORB feature matching requires cv2, so this is a fallback using template matching.
    """
    # Convert to numpy if needed
    if not isinstance(needle, np.ndarray):
        needle_np = np.array(needle)
    else:
        needle_np = needle
    
    if not isinstance(haystack, np.ndarray):
        haystack_np = np.array(haystack)
    else:
        haystack_np = haystack
    
    # Handle alpha channels
    if len(needle_np.shape) == 3 and needle_np.shape[2] == 4:
        needle_np = needle_np[:, :, :3]
    if len(haystack_np.shape) == 3 and haystack_np.shape[2] == 4:
        haystack_np = haystack_np[:, :, :3]
    
    # Use template matching as fallback
    try:
        _, max_val, _, max_loc = templateMatch(needle_np, haystack_np)
        
        # Return center of template at found location
        h, w = needle_np.shape[:2]
        center_x = max_loc[0] + w // 2
        center_y = max_loc[1] + h // 2
        
        return (center_x, center_y)
    except TemplateTooLargeError:
        return None

