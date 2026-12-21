
import xml.etree.ElementTree as ET
from pathlib import Path


class XMLCatalog:
    """Reads valid course, class, room and time choices from ITC XML files."""

    def __init__(self, project_dir):
        self.root_dir = Path(project_dir)

        self.xml_files = {
            "lums-sum17": (
                self.root_dir / "itc2019_raw/instances/lums-sum17.xml"
            ),
            "wbg-fal10": (
                self.root_dir / "itc2019_raw/instances/wbg-fal10/wbg-fal10.xml"
            ),
        }

        self.instances = {}

        for instance_id, xml_path in self.xml_files.items():
            if not xml_path.exists():
                raise FileNotFoundError(
                    f"XML file not found: {xml_path}"
                )

            self.instances[instance_id] = self._parse_instance(
                instance_id, xml_path
            )

    def _parse_instance(self, instance_id, xml_path):
        root = ET.parse(xml_path).getroot()

        rooms = {}

        for room in root.findall("./rooms/room"):
            room_id = room.get("id")
            capacity = room.get("capacity")

            if room_id is None or capacity is None:
                continue

            rooms[room_id] = {
                "room_id": room_id,
                "room_capacity": int(capacity)
            }

        courses = {}
        classes = {}

        for course in root.findall("./courses/course"):
            course_id = course.get("id")

            if course_id is None:
                continue

            course_entry = {
                "course_id": course_id,
                "configurations": []
            }

            for config in course.findall("./config"):
                config_id = config.get("id")

                for subpart in config.findall("./subpart"):
                    subpart_id = subpart.get("id")

                    for cls in subpart.findall("./class"):
                        class_id = cls.get("id")
                        class_limit = cls.get("limit")

                        if class_id is None or class_limit is None:
                            continue

                        allowed_rooms = []

                        for room in cls.findall("./room"):
                            room_id = room.get("id")

                            if room_id not in rooms:
                                continue

                            allowed_rooms.append({
                                **rooms[room_id],
                                "room_penalty": int(room.get("penalty", 0))
                            })

                        time_options = []

                        for index, time in enumerate(cls.findall("./time")):
                            days = time.get("days", "")
                            weeks = time.get("weeks", "")

                            if len(days) != 7:
                                continue

                            time_options.append({
                                "time_option_id": index,
                                "days_pattern": days,
                                "start_slot": int(time.get("start")),
                                "duration": int(time.get("length")),
                                "weeks_pattern": weeks,
                                "time_penalty": int(time.get("penalty", 0))
                            })

                        class_entry = {
                            "instance_id": instance_id,
                            "course_id": course_id,
                            "config_id": config_id,
                            "subpart_id": subpart_id,
                            "class_id": class_id,
                            "class_limit": int(class_limit),
                            "rooms": allowed_rooms,
                            "times": time_options
                        }

                        classes[class_id] = class_entry

                        course_entry["configurations"].append({
                            "config_id": config_id,
                            "subpart_id": subpart_id,
                            "class_id": class_id
                        })

            courses[course_id] = course_entry

        return {
            "rooms": rooms,
            "courses": courses,
            "classes": classes
        }

    def get_instances(self):
        return [
            {"instance_id": instance_id, "label": label}
            for instance_id, label in [
                ("lums-sum17", "LUMS SUM17"),
                ("wbg-fal10", "WBG FAL10")
            ]
        ]

    def get_courses(self, instance_id):
        instance = self._get_instance(instance_id)

        return [
            {
                "course_id": course["course_id"],
                "class_count": len(course["configurations"])
            }
            for course in instance["courses"].values()
        ]

    def get_classes(self, instance_id, course_id):
        instance = self._get_instance(instance_id)

        if course_id not in instance["courses"]:
            raise KeyError("Course not found.")

        course = instance["courses"][course_id]

        return [
            {
                "class_id": item["class_id"],
                "config_id": item["config_id"],
                "subpart_id": item["subpart_id"]
            }
            for item in course["configurations"]
        ]

    def get_class(self, instance_id, course_id, class_id):
        instance = self._get_instance(instance_id)

        if course_id not in instance["courses"]:
            raise KeyError("Course not found.")

        class_entry = instance["classes"].get(class_id)

        if class_entry is None or class_entry["course_id"] != course_id:
            raise KeyError("Class does not belong to the selected course.")

        return class_entry

    def _get_instance(self, instance_id):
        if instance_id not in self.instances:
            raise KeyError("Unknown timetable instance.")

        return self.instances[instance_id]
