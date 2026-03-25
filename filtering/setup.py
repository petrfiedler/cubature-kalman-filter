from setuptools import setup, find_packages

setup(
    name='filtering',
    version='0.1',
    description='Filtering algorithms for state estimation',
    author='Petr Fiedler',
    author_email='fiedlpe5@fit.cvut.cz',
    packages=find_packages(),
    install_requires=[
        'numpy',
    ]
)
