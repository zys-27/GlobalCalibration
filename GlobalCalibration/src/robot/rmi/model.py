from enum import Enum
from dataclasses import dataclass
from loguru import logger


# 定义枚举类型
class CmdType(Enum):
    COMMUNICATION = "COMMUNICATION"
    COMMAND = "COMMAND"
    INSTRUCTION = "INSTRUCTION"

class MotionType(Enum):
    ABS = "ABS"
    REL = "REL"

class SpeedType(Enum):
    MMSEC = "mmSec"
    INCHMIN = "InchMin"
    TIME = "Time"
    PERC = "Percent"

class TermType(Enum):
    FINE = "FINE"
    CNT = "CNT"
    CR = "CR"

class PortValue(Enum):
    ON = "ON"
    OFF = "OFF"

class State(Enum):
    DISCONNECTED = "DISCONNECTED"
    CONNECTED = "CONNECTED"
    NOT_READY = "NOT_READY"
    READY = "READY"
    INITIALIZED = "INITIALIZED"
    RESET = "RESET"
    VOID = "VOID"
    ABORT = "ABORT"
    ERROR = "ERROR"

class Mode(Enum):
    NONE = "NONE"
    IDLE = "IDLE"
    POSITION = "POSITION"
    VELOCITY = "VELOCITY"
    POSVEL = "POSVEL"
    EFFORT = "EFFORT"

# 定义结构体
@dataclass
class Connection:
    ip_address: str
    port_number: int
    major_version: int
    minor_version: int

@dataclass
class Status:
    servo_ready: int
    tp_mode: int
    rmi_motion_status: int
    program_status: int
    single_step_mode: int
    number_u_tool: int
    number_u_frame: int
    next_sequence_id: int

@dataclass
class Pose:
    x: float
    y: float
    z: float
    w: float
    p: float
    r: float
    ext_1: float
    ext_2: float
    ext_3: float

@dataclass
class JointAngle:
    jnt_1: float
    jnt_2: float
    jnt_3: float
    jnt_4: float
    jnt_5: float
    jnt_6: float
    jnt_7: float
    jnt_8: float
    jnt_9: float

@dataclass
class Configuration:
    u_tool_number: int
    u_frame_number: int
    front: int
    up: int
    left: int
    flip: int
    turn_4: int
    turn_5: int
    turn_6: int

@dataclass
class SpeedInfo:
    speed_type: SpeedType
    speed_value: int

@dataclass
class TermInfo:
    term_type: TermType
    term_value: int

@dataclass
class FrameInfo:
    frame_number: int
    pose: Pose

@dataclass
class ToolInfo:
    tool_number: int
    pose: Pose

@dataclass
class DINInfo:
    port_number: int
    port_value: PortValue

@dataclass
class CartesianPosition:
    time_tag: int
    configuration: Configuration
    pose: Pose

@dataclass
class JointPosition:
    time_tag: int
    joint_angle: JointAngle

@dataclass
class PositionRegisterInfo:
    register_number: int
    configuration: Configuration
    pose: Pose

@dataclass
class TCPSpeedInfo:
    time_tag: int
    tcp_speed: float
