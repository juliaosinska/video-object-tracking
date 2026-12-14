import math

# WŁASNE: simple centroid tracker
class CentroidTracker:
    def __init__(self, max_distance=50, max_disappeared=10, max_trail=30):
        self.next_id = 1
        self.objects = {}  
        self.max_distance = max_distance
        self.max_disappeared = max_disappeared
        self.max_trail = max_trail

    def register(self, detection):
        self.objects[self.next_id] = {
            "centroid": detection['centroid'],
            "bounding_box": detection['bounding_box'],
            "area": detection['area'],
            "disappeared": 0,
            "trail": [detection['centroid']]
        }
        self.next_id += 1

    def update(self, detections):
        # 1. all pairs (distance, object id, detection index)
        pairs = []
        for object_id, object_data in self.objects.items():
            for detection_index, detection in enumerate(detections):
                distance = math.dist(object_data['centroid'], detection['centroid'])
                pairs.append((distance, object_id, detection_index))
        
        # 2. sort by distance
        pairs.sort(key=lambda x: x[0])

        # 3. matching from the closest pair
        used_objects = set()
        used_detections = set()

        for distance, object_id, detection_index in pairs:
            if distance > self.max_distance:
                break

            if object_id in used_objects or detection_index in used_detections:
                continue

            used_objects.add(object_id)
            used_detections.add(detection_index)
            obj = self.objects[object_id]
            detection = detections[detection_index]
            obj['centroid'] = detection['centroid']
            obj['bounding_box'] = detection['bounding_box']
            obj['area'] = detection['area']
            obj['disappeared'] = 0
            obj['trail'].append(detection['centroid'])
            obj['trail'] = obj['trail'][-self.max_trail:]
                
        # 4. objects without a detection
        for object_id in list(self.objects.keys()):
            if object_id not in used_objects:
                self.objects[object_id]['disappeared'] += 1
                if self.objects[object_id]['disappeared'] > self.max_disappeared:
                    del self.objects[object_id]

        # 5. detections without an object -> new ids
        for detection_index, detection in enumerate(detections):
            if detection_index not in used_detections:
                self.register(detection)

        return self.objects