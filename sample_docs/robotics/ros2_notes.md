# ROS2 Retrieval Notes

ROS2 uses DDS for transport and a node-graph execution model. Nodes communicate
over topics, services, and actions. A retriever in an agentic pipeline maps well
onto this: each capability (retrieve, grade, search, generate) is an isolated
node with typed inputs and outputs, and conditional control decides traversal.
