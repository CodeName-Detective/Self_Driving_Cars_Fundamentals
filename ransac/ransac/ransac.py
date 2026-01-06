import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point
from sensor_msgs.msg import LaserScan
import yaml
import numpy as np

class SceneConstructor(Node):
    def __init__(self):
        super().__init__("ransac")
        
        self.declare_parameter('viz_topic', '/ransac_markers')
        self.declare_parameter('trials', 10)
        self.declare_parameter('distance_threshold', 0.1)
        self.declare_parameter('remain_ratio', 0.05)
        
        self.viz_topic = self.get_parameter('viz_topic').get_parameter_value().string_value
        self.trials = self.get_parameter('trials').get_parameter_value().integer_value
        self.distance_threshold = self.get_parameter('distance_threshold').get_parameter_value().double_value
        self.remain_ratio = self.get_parameter('remain_ratio').get_parameter_value().double_value
        
        self.line_list = []
        
        
        self.publisher_ = self.create_publisher(Marker, self.viz_topic, 10)
        
        self.pub_timer = self.create_timer(5.0, self.publish_marker)
        
        # Initialize publishers and subscribers
        self.subscription = self.create_subscription(
            LaserScan,
            '/scan',
            self.listener_marker_publisher_callback,
            10)
    
    def listener_marker_publisher_callback(self, msg):
        ranges = np.array(msg.ranges)
        angle_min = msg.angle_min
        angle_increment = msg.angle_increment
        
        
        # Polar Coordinates to Cartesian
        coordinates = np.zeros((ranges.shape[0], 2))
        angles = angle_min + np.arange(len(ranges)) * angle_increment
        coordinates[:, 0] = ranges * np.cos(angles)
        coordinates[:, 1] = ranges * np.sin(angles)
        
        
        self.line_list = []
        #points_can_remain = int(self.remain_ratio * ranges.shape[0])
        
        sectors = [coordinates[:90].copy(), coordinates[90:180].copy(),coordinates[180:270].copy(), coordinates[270:].copy()]
        
        for sector in sectors:
            points_can_remain = int(self.remain_ratio * sector.shape[0])
            while points_can_remain < sector.shape[0]:
                max_inliners = float('-inf')
                max_inliners_bool_set = None
                marker_points = None
                for _ in range(self.trials):
                    idx1, idx2 = np.random.choice(np.arange(sector.shape[0]), size=2, replace=False)
                    x1, y1 = sector[idx1]
                    x2, y2 = sector[idx2]

                    x0, y0 = sector[:, 0], sector[:, 1]

                    numerator = np.abs((y2 - y1)*x0 - (x2 - x1)*y0 + x2*y1 - y2*x1)
                    denominator = np.sqrt((y2 - y1)**2 + (x2 - x1)**2)
                    distance = np.array(numerator/denominator)
                    
                    inliners_bool = distance <= self.distance_threshold
                    
                    inliners_count = np.sum(inliners_bool)
                    
                    if inliners_count > max_inliners:
                        max_inliners = inliners_count
                        max_inliners_bool_set = inliners_bool.copy()
                
                inliners = sector[max_inliners_bool_set]
                
                max_distance = float('-inf')
                for _ in range(50):
                    idx1, idx2 = np.random.choice(np.arange(inliners.shape[0]), size=2, replace=False)
                    x1, y1 = inliners[idx1]
                    x2, y2 = inliners[idx2]
                    distance = np.sqrt((y2 - y1)**2 + (x2 - x1)**2)
                    
                    if distance > max_distance:
                        marker_points = (x1,y1,x2,y2)
                        max_distance = distance
                
                self.line_list.append(marker_points)
                sector = sector[~max_inliners_bool_set]


    def publish_marker(self):
        marker = Marker()
        marker.header.frame_id = "map" # frame_id is not the same as the topic name. rviz defaults to map frame
        marker.header.stamp = rclpy.time.Time().to_msg()
        marker.ns = "line"
        marker.id = 0
        marker.type = Marker.LINE_LIST # LINE_LIST is used to draw multiple lines
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.1 # line width

        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        # self.line_list is of the form [[5,5,10,10],[-5,-5,-10,-10],[5,-5,10,-10],
        # [-5,5,-10,10],[-2,2,2,2],[2,2,2,-2],[2,-2,-2,-2],[-2,-2,-2,2]]
        for line in self.line_list:
            # lines are drawn between consecutive pairs of points
            print(line)
            p1 = Point()
            p1.x = float(line[0])
            p1.y = float(line[1])
            marker.points.append(p1)

            p2 = Point()
            p2.x = float(line[2])
            p2.y = float(line[3])
            marker.points.append(p2)

        self.publisher_.publish(marker)


def main(args=None):
    rclpy.init()
    sc = SceneConstructor()
    rclpy.spin(sc)
    sc.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()