from setuptools import setup

setup(
    name="robopet_gestures",
    version="0.1.0",
    packages=["robopet_gestures"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/robopet_gestures"]),
        ("share/robopet_gestures", ["package.xml"]),
        ("share/robopet_gestures/checkpoints", ["checkpoints/gesture_model.npz"]),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": [
        "hand_sign_node = robopet_gestures.hand_sign_node:main",
    ]},
)
