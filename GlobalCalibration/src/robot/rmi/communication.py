from enum import Enum
from dataclasses import dataclass
from loguru import logger
from .model import *


class RMICommunication:
    def __init__(self):
        pass
    
    # Communication methods
    def cmc_Connect(self) -> str:
        return '{"Communication":"FRC_Connect"}\r\n'

    def cmc_Disconnect(self) -> str:
        return '{"Communication":"FRC_Disconnect"}\r\n'

    def cmc_Terminate(self) -> str:
        return '{"Communication":"FRC_Terminate"}\r\n'

    # Command methods
    def cmd_Initialize(self) -> str:
        return '{"Command":"FRC_Initialize"}\r\n'

    def cmd_Abort(self) -> str:
        return '{"Command":"FRC_Abort"}\r\n'

    def cmd_Pause(self) -> str:
        return '{"Command":"FRC_Pause"}\r\n'

    def cmd_Continue(self) -> str:
        return '{"Command":"FRC_Continue"}\r\n'

    def cmd_ReadError(self) -> str:
        return '{"Command":"FRC_ReadError"}\r\n'

    def cmd_SetUFrameUTool(self, frame_number: int, tool_number: int) -> str:
        msg = f'{{"Command":"FRC_SetUFrameUTool","UFrameNumber":{frame_number},"UToolNumber":{tool_number}}}\r\n'
        return msg

    def cmd_GetStatus(self) -> str:
        return '{"Command":"FRC_GetStatus"}\r\n'

    def cmd_ReadUFrameData(self, frame_number: int) -> str:
        msg = f'{{"Command":"FRC_ReadUFrameData","FrameNumber":{frame_number}}}\r\n'
        return msg

    def cmd_WriteUFrameData(self, frame_number: int, pose: Pose) -> str:
        msg = f'{{"Command":"FRC_WriteUFrameData","FrameNumber":{frame_number},"Frame":{{"X":{pose.x},"Y":{pose.y},"Z":{pose.z},"W":{pose.w},"P":{pose.p},"R":{pose.r}}}}}\r\n'
        return msg

    def cmd_ReadUToolData(self, tool_number: int) -> str:
        msg = f'{{"Command":"FRC_ReadUToolData","ToolNumber":{tool_number}}}\r\n'
        return msg

    def cmd_WriteUToolData(self, tool_number: int, pose: Pose) -> str:
        msg = f'{{"Command":"FRC_WriteUToolData","ToolNumber":{tool_number},"Frame":{{"X":{pose.x},"Y":{pose.y},"Z":{pose.z},"W":{pose.w},"P":{pose.p},"R":{pose.r}}}}}\r\n'
        return msg

    def cmd_ReadDIN(self, input_port_number: int) -> str:
        msg = f'{{"Command":"FRC_ReadDIN","PortNumber":{input_port_number}}}\r\n'
        return msg

    def cmd_WriteDOUT(self, output_port_number: int, port_value: PortValue) -> str:
        msg = f'{{"Command":"FRC_WriteDOUT","PortNumber":{output_port_number},'
        if port_value == PortValue.ON:
            msg += '"PortValue":"ON"}}\r\n'
        elif port_value == PortValue.OFF:
            msg += '"PortValue":"OFF"}}\r\n'
        else:
            logger.error(f"Invalid PortValue requested. Supported values are {PortValue.ON.value} or {PortValue.OFF.value}.")
        return msg

    def cmd_ReadCartesianPosition(self) -> str:
        return '{"Command":"FRC_ReadCartesianPosition"}\r\n'

    def cmd_ReadJointAngles(self) -> str:
        return '{"Command":"FRC_ReadJointAngles"}\r\n'

    def cmd_SetOverRide(self, override: int) -> str:
        if override > 100:
            override = 100
            logger.warning(f"Requested override out of bounds, defaulting to {override}")
        elif override < 0:
            override = 0
            logger.warning(f"Requested override out of bounds, defaulting to {override}")
        msg = f'{{"Command":"FRC_SetOverRide","Value":{override}}}\r\n'
        return msg

    def cmd_GetUFrameUTool(self) -> str:
        return '{"Command":"FRC_GetUFrameUTool"}\r\n'

    def cmd_ReadPositionRegister(self, register_number: int) -> str:
        msg = f'{{"Command":"FRC_ReadPositionRegister","RegisterNumber":{register_number}}}\r\n'
        return msg

    def cmd_WritePositionRegister(self, register_number: int, configuration: Configuration, pose: Pose) -> str:
        msg = f'{{"Command":"FRC_WritePositionRegister","RegisterNumber":{register_number},"Configuration":{{"UToolNumber":{configuration.u_tool_number},"UFrameNumber":{configuration.u_frame_number},"Front":{configuration.front},"Up":{configuration.up},"Left":{configuration.left},"Flip":{configuration.flip},"Turn4":{configuration.turn_4},"Turn5":{configuration.turn_5},"Turn6":{configuration.turn_6}}},"Position":{{"X":{pose.x},"Y":{pose.y},"Z":{pose.z},"W":{pose.w},"P":{pose.p},"R":{pose.r}}}}}\r\n'
        return msg

    def cmd_Reset(self) -> str:
        return '{"Command":"FRC_Reset"}\r\n'

    def cmd_ReadTCPSpeed(self) -> str:
        return '{"Command":"FRC_ReadTCPSpeed"}\r\n'

    # Instruction methods
    def ins_WaitDin(self, sequence_id: int, input_port_number: int, port_value: PortValue) -> str:
        msg = f'{{"Instruction":"FRC_WaitDin","SequenceID":{sequence_id},"PortNumber":{input_port_number},'
        if port_value == PortValue.ON:
            msg += '"PortValue":"ON"}}\r\n'
        elif port_value == PortValue.OFF:
            msg += '"PortValue":"OFF"}}\r\n'
        else:
            logger.error(f"Invalid PortValue requested. Supported values are {PortValue.ON.value} or {PortValue.OFF.value}.")
        return msg

    def ins_SetUFrame(self, sequence_id: int, frame_number: int) -> str:
        msg = f'{{"Instruction":"FRC_SetUFrame","SequenceID":{sequence_id},"FrameNumber":{frame_number}}}\r\n'
        return msg

    def ins_SetUTool(self, sequence_id: int, tool_number: int) -> str:
        msg = f'{{"Instruction":"FRC_SetUTool","SequenceID":{sequence_id},"ToolNumber":{tool_number}}}\r\n'
        return msg

    def ins_WaitTime(self, sequence_id: int, time: float) -> str:
        msg = f'{{"Instruction":"FRC_WaitTime","SequenceID":{sequence_id},"Time":{time}}}\r\n'
        return msg

    def ins_PayLoad(self, sequence_id: int, schedule_number: int) -> str:
        msg = f'{{"Instruction":"FRC_PayLoad","SequenceID":{sequence_id},"ScheduleNumber":{schedule_number}}}\r\n'
        return msg

    def ins_LinearMotion(self, sequence_id: int, motion_type: MotionType, configuration: Configuration, pose: Pose, speed_info: SpeedInfo, term_info: TermInfo) -> str:
        msg = f'{{"Instruction":"FRC_LinearMotion","SequenceID":{sequence_id},"Configuration":{{"UToolNumber":{configuration.u_tool_number},"UFrameNumber":{configuration.u_frame_number},"Front":{configuration.front},"Up":{configuration.up},"Left":{configuration.left},"Flip":{configuration.flip},"Turn4":{configuration.turn_4},"Turn5":{configuration.turn_5},"Turn6":{configuration.turn_6}}},"Position":{{"X":{pose.x},"Y":{pose.y},"Z":{pose.z},"W":{pose.w},"P":{pose.p},"R":{pose.r}}},"SpeedType":"{speed_info.speed_type.value}","Speed":{speed_info.speed_value},"TermType":"{term_info.term_type.value}","TermValue":{term_info.term_value}}}\r\n'
        if motion_type == MotionType.REL:
            msg = msg.replace("FRC_LinearMotion", "FRC_LinearRelative")
        elif motion_type != MotionType.ABS:
            logger.error(f"Invalid MotionType requested. Supported values are {MotionType.ABS.value} or {MotionType.REL.value}.")
        return msg

    def ins_JointMotion(self, sequence_id: int, motion_type: MotionType, configuration: Configuration, pose: Pose, speed_info: SpeedInfo, term_info: TermInfo) -> str:
        msg = f'{{"Instruction":"FRC_JointMotion","SequenceID":{sequence_id},"Configuration":{{"UToolNumber":{configuration.u_tool_number},"UFrameNumber":{configuration.u_frame_number},"Front":{configuration.front},"Up":{configuration.up},"Left":{configuration.left},"Flip":{configuration.flip},"Turn4":{configuration.turn_4},"Turn5":{configuration.turn_5},"Turn6":{configuration.turn_6}}},"Position":{{"X":{pose.x},"Y":{pose.y},"Z":{pose.z},"W":{pose.w},"P":{pose.p},"R":{pose.r}}},"SpeedType":"{speed_info.speed_type.value}","Speed":{speed_info.speed_value},"TermType":"{term_info.term_type.value}","TermValue":{term_info.term_value}}}\r\n'
        if motion_type == MotionType.REL:
            msg = msg.replace("FRC_JointMotion", "FRC_JointRelative")
        elif motion_type != MotionType.ABS:
            logger.error(f"Invalid MotionType requested. Supported values are {MotionType.ABS.value} or {MotionType.REL.value}.")
        return msg

    def ins_CircularMotion(self, sequence_id: int, motion_type: MotionType, configuration: Configuration, via_configuration: Configuration, pose: Pose, via_pose: Pose, speed_info: SpeedInfo, term_info: TermInfo) -> str:
        msg = f'{{"Instruction":"FRC_CircularMotion","SequenceID":{sequence_id},"Configuration":{{"UToolNumber":{configuration.u_tool_number},"UFrameNumber":{configuration.u_frame_number},"Front":{configuration.front},"Up":{configuration.up},"Left":{configuration.left},"Flip":{configuration.flip},"Turn4":{configuration.turn_4},"Turn5":{configuration.turn_5},"Turn6":{configuration.turn_6}}},"Position":{{"X":{pose.x},"Y":{pose.y},"Z":{pose.z},"W":{pose.w},"P":{pose.p},"R":{pose.r}}},"ViaConfiguration":{{"UToolNumber":{via_configuration.u_tool_number},"UFrameNumber":{via_configuration.u_frame_number},"Front":{via_configuration.front},"Up":{via_configuration.up},"Left":{via_configuration.left},"Flip":{via_configuration.flip},"Turn4":{via_configuration.turn_4},"Turn5":{via_configuration.turn_5},"Turn6":{via_configuration.turn_6}}},"ViaPosition":{{"X":{via_pose.x},"Y":{via_pose.y},"Z":{via_pose.z},"W":{via_pose.w},"P":{via_pose.p},"R":{via_pose.r}}},"SpeedType":"{speed_info.speed_type.value}","Speed":{speed_info.speed_value},"TermType":"{term_info.term_type.value}","TermValue":{term_info.term_value}}}\r\n'
        if motion_type == MotionType.REL:
            msg = msg.replace("FRC_CircularMotion", "FRC_CircularRelative")
        elif motion_type != MotionType.ABS:
            logger.error(f"Invalid MotionType requested. Supported values are {MotionType.ABS.value} or {MotionType.REL.value}.")
        return msg

    def ins_JointMotionJRep(self, sequence_id: int, motion_type: MotionType, joint_angle: JointAngle, speed_info: SpeedInfo, term_info: TermInfo) -> str:
        msg = f'{{"Instruction":"FRC_JointMotionJRep","SequenceID":{sequence_id},"JointAngle":{{"J1":{joint_angle.jnt_1},"J2":{joint_angle.jnt_2},"J3":{joint_angle.jnt_3},"J4":{joint_angle.jnt_4},"J5":{joint_angle.jnt_5},"J6":{joint_angle.jnt_6},"J7":{joint_angle.jnt_7},"J8":{joint_angle.jnt_8},"J9":{joint_angle.jnt_9}}},"SpeedType":"{speed_info.speed_type.value}","Speed":{speed_info.speed_value},"TermType":"{term_info.term_type.value}","TermValue":{term_info.term_value},"NoBlend":"ON"}}\r\n'
        if motion_type == MotionType.REL:
            msg = msg.replace("FRC_JointMotionJRep", "FRC_JointRelativeJRep")
        elif motion_type != MotionType.ABS:
            logger.error(f"Invalid MotionType requested. Supported values are {MotionType.ABS.value} or {MotionType.REL.value}.")
        return msg

    def ins_LinearMotionJRep(self, sequence_id: int, motion_type: MotionType, joint_angle: JointAngle, speed_info: SpeedInfo, term_info: TermInfo) -> str:
        msg = f'{{"Instruction":"FRC_LinearMotionJRep","SequenceID":{sequence_id},"JointAngles":{{"J1":{joint_angle.jnt_1},"J2":{joint_angle.jnt_2},"J3":{joint_angle.jnt_3},"J4":{joint_angle.jnt_4},"J5":{joint_angle.jnt_5},"J6":{joint_angle.jnt_6},"J7":{joint_angle.jnt_7},"J8":{joint_angle.jnt_8},"J9":{joint_angle.jnt_9}}},"SpeedType":"{speed_info.speed_type.value}","Speed":{speed_info.speed_value},"TermType":"{term_info.term_type.value}","TermValue":{term_info.term_value}}}\r\n'
        if motion_type == MotionType.REL:
            msg = msg.replace("FRC_LinearMotionJRep", "FRC_LinearRelativeJRep")
        elif motion_type != MotionType.ABS:
            logger.error(f"Invalid MotionType requested. Supported values are {MotionType.ABS.value} or {MotionType.REL.value}.")
        return msg